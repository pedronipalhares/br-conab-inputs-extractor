"""
Extractor for CONAB agricultural inputs data

Source: CONAB "Consulta Preços de Insumos".

In 2026 CONAB retired the legacy Struts app at
consultaweb.conab.gov.br/consultas/consultaInsumo.do (the path is now blocked
at the Apache layer and answers 403 for every request, while its sibling
actions such as consultaArmazem.do still serve normally). The consultation now
lives at https://sistemas.conab.gov.br/consulta-precos-insumos/ , an Angular
front-end backed by the public REST API used below. No auth and no captcha:
the captcha in the SPA is a client-side form validator only.

The REST API takes a year RANGE and returns every UF in one response, so the
whole dataset is 10 requests (one per group/subgroup) instead of the 800
per-state-per-year Excel downloads the legacy scraper needed.
"""
import pandas as pd
import requests
import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import urllib3
from import_utils import save_dataset, ensure_datasets_dir

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from offline_io import track_run, record_series  # noqa: E402
OFFLINE_ENABLED = True
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
import time  # noqa: E402
from requests.adapters import HTTPAdapter  # noqa: E402
from urllib3.util.retry import Retry  # noqa: E402

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Disable SSL warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# One request per group/subgroup - keep the fan-out gentle on a gov endpoint.
MAX_WORKERS = 5
MAX_RETRIES = 4
REQUEST_TIMEOUT = 180

# Month columns as returned by the API, in calendar order.
MONTH_FIELDS = [
    'janeiro', 'fevereiro', 'marco', 'abril', 'maio', 'junho',
    'julho', 'agosto', 'setembro', 'outubro', 'novembro', 'dezembro'
]


class ConabInputsExtractor:
    """Extractor for CONAB agricultural inputs data"""

    def __init__(self):
        """Initialize the extractor"""
        # Public REST API behind https://sistemas.conab.gov.br/consulta-precos-insumos/
        self.base_url = (
            'https://barramento.conab.gov.br/consulta-precos-insumos-rs/api/consulta/insumos'
        )
        self.filename = 'BR_CONAB_INPUTS.csv'

        self.headers = {
            'Accept': 'application/json, text/plain, */*',
            'Accept-Language': 'pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7',
            'Origin': 'https://sistemas.conab.gov.br',
            'Referer': 'https://sistemas.conab.gov.br/consulta-precos-insumos/home',
            'User-Agent': (
                'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 '
                '(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36'
            ),
        }

        # Track HTTP response statistics
        self.response_stats: Dict[str, int] = {}

        # Group / subgroup ids as served by /consultar/grupos and
        # /consultar/subgroups. The keys are the labels written to the CSV and
        # read back by the dashboard - do not rename them.
        self.groups = {
            'AGROTOXICO': 9,
            'FERTILIZANTES': 27,
            'MATERIAL PROPAGATIVO': 39
        }

        self.subgroups = {
            'AGROTOXICO': {
                'ACARICIDA': 28,
                'ESPALHANTE / ADJUVANTE': 29,
                'FUNGICIDA': 30,
                'HERBICIDA': 31,
                'INSETICIDA': 33,
                'ESTIMULANTE/REGULADOR DE CRESCIMENTO': 35
            },
            'FERTILIZANTES': {
                # The legacy scraper sent 28 here (the AGROTOXICO acaricida id),
                # which silently returned nothing. The real id is 32.
                'INOCULANTE': 32,
                'ORGANICO': 70,
                'QUIMICO': 71
            },
            'MATERIAL PROPAGATIVO': {
                'SEMENTES': 140
            }
        }

        # The API returns every UF in one response; we keep the historical state
        # scope so the national averages charted downstream stay comparable.
        self.states = [
            'SP', 'MG', 'PR', 'RS', 'SC', 'MT', 'MS', 'GO', 'BA', 'MA'
        ]

        self.start_year = 2019
        self.end_year = datetime.now().year
        logger.info(f"Configured to extract data from {self.start_year} to {self.end_year}")

        # Configure session with retries
        self.session = requests.Session()
        retry_strategy = Retry(
            total=MAX_RETRIES,
            backoff_factor=1.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=['GET']
        )
        adapter = HTTPAdapter(max_retries=retry_strategy, pool_connections=20, pool_maxsize=20)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        self.session.headers.update(self.headers)
        self.session.verify=True

    def _download_data(self, group: str, subgroup: str) -> Optional[pd.DataFrame]:
        """
        Download the full year range for one group/subgroup, all states.

        Args:
            group: Input group label
            subgroup: Input subgroup label

        Returns:
            Long DataFrame with one row per product/state/month, or None when
            the source genuinely holds no records for this combination.

        Raises:
            RuntimeError: the request failed, so the caller must abort rather
                than write a truncated CSV.
        """
        params = {
            'anoInicial': self.start_year,
            'anoFinal': self.end_year,
            'idGrupo': self.groups[group],
            'idSubgrupo': self.subgroups[group][subgroup],
        }

        started = time.time()
        try:
            response = self.session.get(
                f"{self.base_url}/consultar",
                params=params,
                timeout=REQUEST_TIMEOUT
            )
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(f"Request failed for {group}/{subgroup}: {exc}") from exc

        status_key = str(response.status_code)
        self.response_stats[status_key] = self.response_stats.get(status_key, 0) + 1
        logger.info(
            f"HTTP {response.status_code} - {group}/{subgroup} "
            f"({time.time() - started:.1f}s)"
        )

        # The API answers 404 with a JSON message when a filter combination has
        # no records at all. That is a legitimate empty result, not a failure.
        if response.status_code == 404:
            logger.warning(f"No records for {group}/{subgroup}: {response.text[:200]}")
            return None

        if response.status_code != 200:
            raise RuntimeError(
                f"HTTP {response.status_code} for {group}/{subgroup}: {response.text[:200]}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise RuntimeError(f"Non-JSON response for {group}/{subgroup}: {exc}") from exc

        if not payload:
            logger.warning(f"Empty payload for {group}/{subgroup}")
            return None

        raw = pd.DataFrame(payload)

        missing = {'produto', 'uf', 'ano', 'unidadeMedida'} - set(raw.columns)
        if missing:
            raise RuntimeError(f"Unexpected schema for {group}/{subgroup}, missing {missing}")

        # One column per month -> one row per month.
        df = raw.melt(
            id_vars=['produto', 'uf', 'ano', 'unidadeMedida'],
            value_vars=[m for m in MONTH_FIELDS if m in raw.columns],
            var_name='MonthName',
            value_name='Value'
        )
        df['Month'] = df['MonthName'].map({m: i for i, m in enumerate(MONTH_FIELDS, 1)})
        df = df.rename(columns={
            'produto': 'Product',
            'uf': 'State',
            'ano': 'Year',
            'unidadeMedida': 'Unit',
        })

        df.Value = pd.to_numeric(df.Value, errors='coerce')
        df = df[df.Value > 0]

        # Keep the historical state scope.
        df = df[df.State.isin(self.states)]

        if df.empty:
            logger.warning(f"No priced records for {group}/{subgroup} in tracked states")
            return None

        df['Group'] = group
        df['SubGroup'] = subgroup

        logger.info(
            f"  └─ {group}/{subgroup}: {len(df):,} records, "
            f"years {int(df.Year.min())}-{int(df.Year.max())}, "
            f"{df.State.nunique()} states"
        )

        return df[['Year', 'Month', 'State', 'Group', 'SubGroup', 'Product', 'Unit', 'Value']]

    def extract(self) -> pd.DataFrame:
        """
        Extract agricultural inputs data from CONAB

        Returns:
            DataFrame with all data
        """
        start_time = time.time()

        jobs: List[Tuple[str, str]] = [
            (group, subgroup)
            for group in self.groups
            for subgroup in self.subgroups[group]
        ]
        logger.info(f"Fetching {len(jobs)} group/subgroup combinations")

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # list() re-raises the first RuntimeError, so a partial upstream
            # failure aborts the run instead of shrinking the CSV.
            all_data = [df for df in executor.map(
                lambda job: self._download_data(*job), jobs
            ) if df is not None]

        if not all_data:
            raise ValueError("No data was extracted")

        result = pd.concat(all_data, ignore_index=True)
        result = result[['Year', 'Month', 'State', 'Group', 'SubGroup', 'Product', 'Unit', 'Value']]
        result = result.reset_index(drop=True)

        result.Year = result.Year.astype(int)
        result.Month = result.Month.astype(int)
        result.Value = result.Value.astype(float)
        result = result[result.Value != 0].reset_index(drop=True)

        # Add date column
        result['Date'] = pd.to_datetime(dict(year=result.Year, month=result.Month, day=1))

        result = result.sort_values(
            ['Year', 'Month', 'State', 'Group', 'SubGroup', 'Product', 'Unit']
        ).reset_index(drop=True)

        # Log data range summary to verify completeness
        min_date = result['Date'].min()
        max_date = result['Date'].max()
        logger.info(f"=" * 80)
        logger.info(f"DATA EXTRACTION SUMMARY:")
        logger.info(f"  Total records extracted: {len(result):,}")
        logger.info(f"  Date range: {min_date.strftime('%Y-%m')} to {max_date.strftime('%Y-%m')}")
        logger.info(f"  Years covered: {sorted(result['Year'].unique().tolist())}")

        # Show month coverage for current year
        current_year_data = result[result['Year'] == self.end_year]
        if not current_year_data.empty:
            current_year_months = sorted(current_year_data['Month'].unique().tolist())
            logger.info(
                f"  {self.end_year} months: {current_year_months} "
                f"({len(current_year_months)} months)"
            )
        else:
            logger.warning(f"  No {self.end_year} data returned by the source")

        logger.info(f"  Total extraction time: {time.time() - start_time:.2f} seconds")
        logger.info(f"=" * 80)

        # Print HTTP response statistics
        logger.info(f"HTTP RESPONSE STATISTICS:")
        total_requests = sum(self.response_stats.values())
        for status, count in sorted(self.response_stats.items()):
            percentage = (count / total_requests * 100) if total_requests > 0 else 0
            logger.info(f"  HTTP {status}: {count} ({percentage:.1f}%)")
        logger.info(f"  Total requests: {total_requests}")
        logger.info(f"=" * 80)

        return result

    def save(self, df: pd.DataFrame) -> None:
        """
        Save extracted data to CSV

        Args:
            df: DataFrame to save
        """
        try:
            output_dir = ensure_datasets_dir()
            output_path = output_dir / self.filename

            save_dataset(df, self.filename, index=False)
            logger.info(f"Saved {len(df)} records to {output_path}")

        except Exception as e:
            raise ValueError(f"Failed to save data: {str(e)}")

def main():
    """Main function to run the extractor"""
    extractor = ConabInputsExtractor()
    data = extractor.extract()
    extractor.save(data)


def run():
    """Entry point that wraps main() with Offline compatibility."""
    with track_run("br_conab_inputs") as stats:
        extractor = ConabInputsExtractor()
        df = extractor.extract()
        extractor.save(df)

        # Dashboard pages filter by Group / Product / Unit / State so we keep
        # all of those in dims. Single series BR_CONAB_INPUTS.
        long = pd.DataFrame({
            "date":  pd.to_datetime(df["Date"]),
            "value": pd.to_numeric(df["Value"], errors="coerce"),
            "dims":  df.apply(
                lambda r: {
                    "group":    r["Group"],
                    "subgroup": r["SubGroup"],
                    "product":  r["Product"],
                    "unit":     r["Unit"],
                    "state":    r["State"],
                },
                axis=1,
            ),
        }).dropna(subset=["value"])
        result = record_series(long, series_id="BR_CONAB_INPUTS", run_id=stats["run_id"])
        stats["rows_written"] += result.rows_written
        stats["rows_added"]   += result.rows_added
        stats["rows_revised"] += result.rows_revised
        logger.info(
            f"Offline BR_CONAB_INPUTS: wrote {result.rows_written}, "
            f"added {result.rows_added}, revised {result.rows_revised}"
        )
        return df


if __name__ == '__main__':
    run()

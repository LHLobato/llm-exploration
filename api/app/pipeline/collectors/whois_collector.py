"""Coletor WHOIS/RDAP e enriquecimento GeoIP/ASN (`has_whois`, `lifetime`, `active_time`, `has_country`, `CCR`, `CCA`)."""

from __future__ import annotations

import ast
import asyncio
import csv
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

DEFAULT_TABLES_DIR = Path(__file__).resolve().parents[3] / "tables"

_ISO2_TO_COUNTRY_NAME: dict[str, str] = {
    "US": "United States",
    "CA": "Canada",
    "DE": "Germany",
    "RU": "Russia",
    "GB": "United Kingdom",
    "UK": "United Kingdom",
    "FR": "France",
    "NL": "The Netherlands",
    "BR": "Brazil",
    "CN": "China",
    "JP": "Japan",
    "IE": "Ireland",
    "CZ": "Czechia",
    "HK": "Hong Kong",
    "SG": "Singapore",
    "SC": "Seychelles",
    "AU": "Australia",
    "KR": "South Korea",
    "ZA": "South Africa",
    "PL": "Poland",
    "VG": "British Virgin Islands",
    "IT": "Italy",
    "ES": "Spain",
    "FI": "Finland",
    "IN": "India",
    "SE": "Sweden",
    "ID": "Indonesia",
    "BE": "Belgium",
    "CH": "Switzerland",
    "VN": "Vietnam",
    "DK": "Denmark",
    "MY": "Malaysia",
    "TR": "Türkiye",
    "BG": "Bulgaria",
    "UA": "Ukraine",
    "AT": "Austria",
    "TW": "Taiwan",
    "RO": "Romania",
    "SK": "Slovakia",
    "CY": "Cyprus",
    "HU": "Hungary",
    "CO": "Colombia",
    "IR": "Iran",
    "LU": "Luxembourg",
    "PT": "Portugal",
    "BD": "Bangladesh",
    "EE": "Estonia",
    "LT": "Lithuania",
    "NO": "Norway",
    "GR": "Greece",
    "PS": "Palestine",
    "KZ": "Kazakhstan",
    "AE": "United Arab Emirates",
    "TH": "Thailand",
    "IL": "Israel",
    "HR": "Croatia",
    "SI": "Slovenia",
    "BZ": "Belize",
    "RS": "Serbia",
    "AR": "Argentina",
    "BY": "Belarus",
    "MX": "Mexico",
    "CL": "Chile",
    "MD": "Moldova",
    "AL": "Albania",
    "PK": "Pakistan",
    "NZ": "New Zealand",
    "IS": "Iceland",
    "SA": "Saudi Arabia",
    "GE": "Georgia",
    "LV": "Latvia",
    "AM": "Armenia",
    "EG": "Egypt",
    "JO": "Jordan",
    "UZ": "Uzbekistan",
    "MU": "Mauritius",
    "NG": "Nigeria",
    "DZ": "Algeria",
    "PH": "Philippines",
    "NP": "Nepal",
    "UY": "Uruguay",
    "PY": "Paraguay",
    "PE": "Peru",
    "MK": "North Macedonia",
    "SM": "San Marino",
    "BA": "Bosnia and Herzegovina",
    "KH": "Cambodia",
    "LK": "Sri Lanka",
    "QA": "Qatar",
    "KE": "Kenya",
    "CR": "Costa Rica",
    "TN": "Tunisia",
    "EC": "Ecuador",
    "MA": "Morocco",
    "CU": "Cuba",
    "MO": "Macao",
    "AZ": "Azerbaijan",
    "MT": "Malta",
    "PA": "Panama",
    "KG": "Kyrgyzstan",
    "MN": "Mongolia",
    "MC": "Monaco",
    "BH": "Bahrain",
    "BN": "Brunei",
    "BO": "Bolivia",
    "UG": "Uganda",
    "IQ": "Iraq",
    "VE": "Venezuela",
    "KW": "Kuwait",
    "LY": "Libya",
    "EU": "Europe",
    "GH": "Ghana",
    "MM": "Myanmar",
    "PR": "Puerto Rico",
    "PF": "French Polynesia",
    "TZ": "Tanzania",
    "BT": "Bhutan",
    "CM": "Cameroon",
    "ET": "Ethiopia",
    "CV": "Cabo Verde",
    "BS": "Bahamas",
    "LB": "Lebanon",
    "LI": "Liechtenstein",
    "FO": "Faroe Islands",
    "VA": "Vatican City",
    "RW": "Rwanda",
    "GT": "Guatemala",
    "LA": "Laos",
    "OM": "Oman",
    "ML": "Mali",
    "GI": "Gibraltar",
    "TT": "Trinidad and Tobago",
    "DM": "Dominica",
    "JM": "Jamaica",
    "AF": "Afghanistan",
    "SY": "Syria",
    "AW": "Aruba",
    "VI": "U.S. Virgin Islands",
    "SN": "Senegal",
    "TO": "Tonga",
    "FJ": "Fiji",
    "IM": "Isle of Man",
    "JE": "Jersey",
    "MZ": "Mozambique",
    "GL": "Greenland",
    "CI": "Ivory Coast",
    "SD": "Sudan",
    "NA": "Namibia",
    "NC": "New Caledonia",
    "AX": "Åland Islands",
    "BF": "Burkina Faso",
    "ZW": "Zimbabwe",
    "BJ": "Benin",
    "VU": "Vanuatu",
    "PG": "Papua New Guinea",
    "LR": "Liberia",
    "AO": "Angola",
    "ZM": "Zambia",
    "ME": "Montenegro",
    "MV": "Maldives",
    "SZ": "Eswatini",
}


@dataclass(frozen=True)
class _TablesCache:
    ccr_map: dict[str, float]
    cca_map: dict[str, float]
    default_ccr: float
    default_cca: float
    domain_enrichment: dict[str, tuple[tuple[str, ...], tuple[str, ...], bool]]
    ip_enrichment: dict[str, tuple[str, str]]
    subnet24_enrichment: dict[str, tuple[str, str]]


@lru_cache(maxsize=4)
def _load_tables_cache(tables_dir_str: str) -> _TablesCache:
    """
    Carrega e faz cache em memória de:
    - `countrytable.csv` (170 países -> CCR)
    - `asntable.csv` (6.211 ASNs -> CCA)
    - `460k_countryenriched.csv` (índice de domínios, IPs exatos e sub-redes /24 com `keep='first'`)
    """
    tables_dir = Path(tables_dir_str)
    ccr_map: dict[str, float] = {}
    cca_map: dict[str, float] = {}
    default_ccr = 0.0
    default_cca = 0.0

    country_csv = tables_dir / "countrytable.csv"
    asn_csv = tables_dir / "asntable.csv"
    enriched_csv = tables_dir / "460k_countryenriched.csv"

    if country_csv.is_file():
        try:
            with country_csv.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    c_name = str(row["country"]).strip()
                    c_val = float(row["CCR"])
                    ccr_map[c_name] = c_val
                    ccr_map[c_name.upper()] = c_val
                    if c_name == "UNKNOWN":
                        default_ccr = c_val
            for iso2, full_name in _ISO2_TO_COUNTRY_NAME.items():
                if full_name.upper() in ccr_map:
                    ccr_map[iso2.upper()] = ccr_map[full_name.upper()]
        except Exception:
            pass

    if asn_csv.is_file():
        try:
            with asn_csv.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    a_name = str(row["asn"]).strip()
                    a_val = float(row["CCA"])
                    cca_map[a_name] = a_val
                    cca_map[a_name.upper()] = a_val
                    if a_name == "UNKNOWN":
                        default_cca = a_val
        except Exception:
            pass

    domain_enrichment: dict[str, tuple[tuple[str, ...], tuple[str, ...], bool]] = {}
    ip_enrichment: dict[str, tuple[str, str]] = {}
    subnet24_enrichment: dict[str, tuple[str, str]] = {}

    if enriched_csv.is_file():
        try:
            c_cache: dict[str, tuple[str, ...]] = {}
            a_cache: dict[str, tuple[str, ...]] = {}
            with enriched_csv.open("r", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                next(reader, None)
                for row in reader:
                    if len(row) < 5:
                        continue
                    name, ips_s, c_s, a_s, hc_s = row[0], row[1], row[2], row[3], row[4]
                    key = name.strip().lower()
                    # Reproduz `drop_duplicates('name', keep='first')` do pipeline de treino
                    if key not in domain_enrichment:
                        cs = c_cache.get(c_s)
                        if cs is None:
                            cs = tuple(ast.literal_eval(c_s))
                            c_cache[c_s] = cs
                        asns = a_cache.get(a_s)
                        if asns is None:
                            asns = tuple(ast.literal_eval(a_s))
                            a_cache[a_s] = asns
                        hc = hc_s.strip() == "True"
                        domain_enrichment[key] = (cs, asns, hc)
                        if ips_s != "[]" and len(ips_s) > 4:
                            ips = ips_s[2:-2].split("', '")
                            for ip, c_val, a_val in zip(ips, cs, asns):
                                ip_enrichment[ip] = (c_val, a_val)
                                dot = ip.rfind(".")
                                if dot > 0:
                                    subnet24_enrichment[ip[:dot]] = (c_val, a_val)
        except Exception:
            pass

    return _TablesCache(
        ccr_map=ccr_map,
        cca_map=cca_map,
        default_ccr=default_ccr,
        default_cca=default_cca,
        domain_enrichment=domain_enrichment,
        ip_enrichment=ip_enrichment,
        subnet24_enrichment=subnet24_enrichment,
    )


@dataclass
class WhoisAndRiskResult:
    """Resultado do coletor WHOIS + GeoIP/ASN (Grupo C — 6 atributos + evidências)."""

    features: dict[str, float]
    whois_evidence: dict[str, Any]
    geo_asn_evidence: dict[str, Any]
    resolved_asn_count: int = 0
    partial: bool = False
    notes: list[str] = field(default_factory=list)


def _normalize_dt(value: Any) -> datetime | None:
    if isinstance(value, list) and value:
        value = value[0]
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


class WhoisAndRiskCollector:
    """
    Calcula os 6 atributos do Grupo C (`WHOIS_RISK_FEATURE_ORDER`):
    - `has_whois` (0.0 ou 1.0)
    - `lifetime` (dias)
    - `active_time` (dias)
    - `has_country` (0.0 ou 1.0)
    - `CCR` (Country Code Risk em [0, 1])
    - `CCA` (Country / ASN Risk em [0, 1])
    """

    def __init__(
        self,
        timeout_s: float = 3.0,
        lookup_path: Path | None = None,
        tables_dir: Path | None = None,
    ) -> None:
        self._timeout_s = timeout_s
        resolved_tables_dir = (tables_dir or DEFAULT_TABLES_DIR).resolve()
        cache = _load_tables_cache(str(resolved_tables_dir))

        self._ccr_map: dict[str, float] = dict(cache.ccr_map)
        self._cca_map: dict[str, float] = dict(cache.cca_map)
        self._default_ccr: float = cache.default_ccr
        self._default_cca: float = cache.default_cca
        self._domain_enrichment = cache.domain_enrichment
        self._ip_enrichment = cache.ip_enrichment
        self._subnet24_enrichment = cache.subnet24_enrichment

        if lookup_path and lookup_path.is_file():
            try:
                data = json.loads(lookup_path.read_text(encoding="utf-8"))
                self._ccr_map.update(
                    {str(k).upper(): float(v) for k, v in data.get("ccr", {}).items()}
                )
                self._cca_map.update(
                    {str(k).upper(): float(v) for k, v in data.get("cca", {}).items()}
                )
                self._default_ccr = float(data.get("default_ccr", self._default_ccr or 0.5))
                self._default_cca = float(data.get("default_cca", self._default_cca or 0.5))
            except Exception:
                pass

    def lookup_ccr(self, country: str) -> float:
        """Retorna o `CCR` correspondente ao nome ou código ISO-2 do país conforme `countrytable.csv`."""
        key = country.strip()
        if key in self._ccr_map:
            return self._ccr_map[key]
        upper = key.upper()
        if upper in self._ccr_map:
            return self._ccr_map[upper]
        mapped = _ISO2_TO_COUNTRY_NAME.get(upper)
        if mapped and mapped.upper() in self._ccr_map:
            return self._ccr_map[mapped.upper()]
        return self._default_ccr

    def lookup_cca(self, asn: str) -> float:
        """Retorna o `CCA` correspondente ao nome do ASN conforme `asntable.csv`."""
        key = asn.strip()
        if key in self._cca_map:
            return self._cca_map[key]
        upper = key.upper()
        if upper in self._cca_map:
            return self._cca_map[upper]
        return self._default_cca

    def compute_risk_scores(
        self,
        countries: list[str] | tuple[str, ...],
        asns: list[str] | tuple[str, ...],
    ) -> tuple[float, float, float]:
        """
        Calcula `(has_country, CCR, CCA)` seguindo exatamente a regra de treino:
        - `CCR` = média aritmética dos CCRs de `countries` (ou `CCR['UNKNOWN']` se vazio)
        - `CCA` = média aritmética dos CCAs de `asns` (ou `CCA['UNKNOWN']` se vazio)
        - `has_country` = `1.0` se existe país diferente de `'UNKNOWN'`, senão `0.0`
        """
        valid_countries = [c.strip() for c in countries if c and c.strip()]
        valid_asns = [a.strip() for a in asns if a and a.strip()]

        has_known_country = any(c.upper() != "UNKNOWN" for c in valid_countries)
        has_country = 1.0 if has_known_country else 0.0

        if valid_countries:
            ccr_vals = [self.lookup_ccr(c) for c in valid_countries]
            ccr = sum(ccr_vals) / len(ccr_vals)
        else:
            ccr = self._default_ccr

        if valid_asns:
            cca_vals = [self.lookup_cca(a) for a in valid_asns]
            cca = sum(cca_vals) / len(cca_vals)
        else:
            cca = self._default_cca

        return has_country, ccr, cca

    def _resolve_geo_asn(
        self,
        domain: str,
        registered_domain: str,
        ips: list[str],
        whois_country: Any,
        whois_asn: Any = None,
    ) -> tuple[list[str], list[str], bool]:
        """
        Resolve `(countries, asns, has_country)` priorizando:
        1. Correspondência exata do domínio/subdomínio em `460k_countryenriched.csv` (`keep='first'`);
        2. Correspondência dos IPs resolvidos (IP exato ou sub-rede `/24`) em `460k_countryenriched.csv`;
        3. Dados de país/ASN retornados pelo WHOIS ao vivo;
        4. Fallback `(['UNKNOWN'], ['UNKNOWN'], False)` alinhado ao treino.
        """
        for candidate in (domain.strip().lower(), registered_domain.strip().lower()):
            if candidate and candidate in self._domain_enrichment:
                cs, asns_tup, hc = self._domain_enrichment[candidate]
                return list(cs), list(asns_tup), hc

        matched_countries: list[str] = []
        matched_asns: list[str] = []
        for ip in ips:
            ip_clean = ip.strip()
            pair = self._ip_enrichment.get(ip_clean)
            if pair is None:
                dot = ip_clean.rfind(".")
                if dot > 0:
                    pair = self._subnet24_enrichment.get(ip_clean[:dot])
            if pair is not None:
                matched_countries.append(pair[0])
                matched_asns.append(pair[1])

        if matched_countries or matched_asns:
            hc = any(c.upper() != "UNKNOWN" for c in matched_countries)
            return (
                matched_countries or ["UNKNOWN"],
                matched_asns or ["UNKNOWN"],
                hc,
            )

        countries: list[str] = []
        asns: list[str] = []
        if isinstance(whois_country, str) and whois_country.strip():
            raw_c = whois_country.strip()
            if len(raw_c) == 2 and raw_c.upper() in _ISO2_TO_COUNTRY_NAME:
                countries.append(_ISO2_TO_COUNTRY_NAME[raw_c.upper()])
            else:
                countries.append(raw_c)

        if isinstance(whois_asn, str) and whois_asn.strip():
            asns.append(whois_asn.strip())

        if countries:
            return countries, (asns or ["UNKNOWN"]), True

        return ["UNKNOWN"], ["UNKNOWN"], False

    def _sync_query_whois(self, registered_domain: str) -> dict[str, Any]:
        import whois  # type: ignore

        w = whois.whois(registered_domain)
        return dict(w) if w else {}

    async def collect(
        self,
        registered_domain: str,
        resolved_ips: list[str] | None = None,
        domain: str | None = None,
    ) -> WhoisAndRiskResult:
        ips = resolved_ips or []
        target_domain = (domain or registered_domain).strip().lower()
        features: dict[str, float] = {
            "has_whois": 0.0,
            "lifetime": 0.0,
            "active_time": 0.0,
            "has_country": 0.0,
            "CCR": self._default_ccr,
            "CCA": self._default_cca,
        }
        whois_evidence: dict[str, Any] = {
            "present": False,
            "creation_date": None,
            "updated_date": None,
            "expiration_date": None,
            "registrar": None,
        }
        geo_asn_evidence: dict[str, Any] = {
            "countries": [],
            "asns": [],
            "ccr": self._default_ccr,
            "cca": self._default_cca,
        }
        notes: list[str] = []
        partial = False

        # 1. Consulta WHOIS com timeout controlado
        raw_whois: dict[str, Any] = {}
        try:
            raw_whois = await asyncio.wait_for(
                asyncio.to_thread(self._sync_query_whois, registered_domain),
                timeout=self._timeout_s,
            )
        except asyncio.TimeoutError:
            partial = True
            notes.append("WHOIS_TIMEOUT")
        except Exception:
            pass

        created_dt = _normalize_dt(raw_whois.get("creation_date"))
        updated_dt = _normalize_dt(raw_whois.get("updated_date"))
        expired_dt = _normalize_dt(raw_whois.get("expiration_date"))
        registrar = raw_whois.get("registrar")
        whois_country = raw_whois.get("country")
        if isinstance(whois_country, list) and whois_country:
            whois_country = whois_country[0]
        whois_asn = raw_whois.get("asn") or raw_whois.get("org")
        if isinstance(whois_asn, list) and whois_asn:
            whois_asn = whois_asn[0]

        if created_dt is not None:
            now_dt = datetime.now(timezone.utc)
            end_ref = expired_dt if (expired_dt and expired_dt > created_dt) else now_dt
            lifetime_years = max(0.0, (end_ref - created_dt).total_seconds() / (86400.0 * 365.0))

            active_ref = updated_dt if (updated_dt and updated_dt >= created_dt) else now_dt
            active_years = max(0.0, (active_ref - created_dt).total_seconds() / (86400.0 * 365.0))

            features["has_whois"] = 1.0
            features["lifetime"] = lifetime_years
            features["active_time"] = active_years

            whois_evidence = {
                "present": True,
                "creation_date": created_dt.isoformat(),
                "updated_date": updated_dt.isoformat() if updated_dt else None,
                "expiration_date": expired_dt.isoformat() if expired_dt else None,
                "registrar": str(registrar) if registrar else None,
            }

        # 2. País / ASN / CCR / CCA alinhados com countrytable.csv, asntable.csv e 460k_countryenriched.csv
        countries, asns, hc_flag = self._resolve_geo_asn(
            domain=target_domain,
            registered_domain=registered_domain,
            ips=ips,
            whois_country=whois_country,
            whois_asn=whois_asn,
        )
        _, ccr_val, cca_val = self.compute_risk_scores(countries, asns)

        features["has_country"] = 1.0 if hc_flag else 0.0
        features["CCR"] = ccr_val
        features["CCA"] = cca_val

        known_asns = [a for a in asns if a and a.upper() != "UNKNOWN"]
        resolved_asn_count = len(set(known_asns)) if known_asns else (1 if ips else 0)

        geo_asn_evidence = {
            "countries": [c for c in countries if c.upper() != "UNKNOWN"],
            "asns": known_asns,
            "ccr": round(features["CCR"], 6),
            "cca": round(features["CCA"], 6),
        }

        return WhoisAndRiskResult(
            features=features,
            whois_evidence=whois_evidence,
            geo_asn_evidence=geo_asn_evidence,
            resolved_asn_count=resolved_asn_count,
            partial=partial,
            notes=notes,
        )

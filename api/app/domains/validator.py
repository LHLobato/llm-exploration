"""Validação e normalização de nomes de domínio aplicando `clean_domain` (`dns-enrich.py`) e `remove_www_prefix` (`filterdata.py`)."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from urllib.parse import urlparse

from app.core.exceptions import InvalidDomainError

_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_RESERVED_TLDS = {"local", "internal", "arpa", "test", "example", "invalid", "localhost"}
_MULTI_PART_PUBLIC_SUFFIXES = {
    "co.uk",
    "org.uk",
    "gov.uk",
    "ac.uk",
    "com.br",
    "net.br",
    "org.br",
    "gov.br",
    "edu.br",
    "com.au",
    "co.jp",
    "co.kr",
    "co.in",
    "com.mx",
    "com.ar",
    "co.za",
}


@dataclass(frozen=True)
class NormalizedDomain:
    """Resultado da validação e normalização de um domínio de entrada."""

    domain: str
    registered_domain: str


def clean_domain(url: str) -> str:
    """
    Extrai apenas o domínio puro de uma URL ou string de entrada (`data/less-is-more/dns-enrich.py`):
    - Remove protocolos (`http://`, `https://`, `//`), caminhos, parâmetros, fragmentos e portas (`:8080`).
    """
    raw = str(url or "").strip().strip('"').strip("'")
    if not raw:
        return ""

    # Se contiver espaço interno ou @ (credencial/email), rejeita antes de extrair
    if any(ch in raw for ch in (" ", "\t", "\n", "@", "*")):
        return ""

    target = raw
    if not target.startswith(("http://", "https://", "//")):
        target = "//" + target

    parsed = urlparse(target)
    netloc = parsed.netloc or ""

    # Trata IPv6 entre colchetes antes de remover porta
    if netloc.startswith("[") and "]" in netloc:
        host = netloc[1 : netloc.index("]")]
    else:
        host = netloc.split(":", 1)[0]

    return host.strip().lower().rstrip(".")


def remove_www_prefix(domain: str) -> str:
    """Remove o prefixo `www.` mantendo paridade com `data/filterdata.py` (`re.sub(r'^www\\.', '', hostname)`)."""
    d = str(domain or "").strip().lower()
    return re.sub(r"^www\.", "", d)


def extract_registered_domain(domain: str) -> str:
    """Extrai o domínio registrável (eTLD+1) usando `tldextract` se instalado ou heurística PSL."""
    try:
        import tldextract  # type: ignore

        ext = tldextract.extract(domain)
        if ext.domain and ext.suffix:
            return f"{ext.domain}.{ext.suffix}"
    except Exception:
        pass

    parts = domain.split(".")
    if len(parts) >= 3:
        last_two = f"{parts[-2]}.{parts[-1]}"
        if last_two in _MULTI_PART_PUBLIC_SUFFIXES:
            return f"{parts[-3]}.{last_two}"
    if len(parts) >= 2:
        return f"{parts[-2]}.{parts[-1]}"
    return domain


def normalize_and_validate_domain(raw_input: str) -> NormalizedDomain:
    """
    Extrai e normaliza o domínio de entrada aplicando `clean_domain` (`dns-enrich.py`)
    e `remove_www_prefix` (`filterdata.py`):
    1. Extrai o hostname puro removendo `http://`, `https://`, `www.`, caminhos, portas e parâmetros.
    2. Rejeita strings vazias, endereços IPv4/IPv6 literais, wildcards ou sufixos reservados.
    3. Converte IDN para ASCII/Punycode (`idna`) e extrai `registered_domain`.
    """
    if not isinstance(raw_input, str):
        raise InvalidDomainError()

    raw = raw_input.strip()
    if not raw:
        raise InvalidDomainError("O nome do domínio não pode ser vazio.")

    if any(token in raw for token in ("@", " ", "\t", "\n", "*", ",")):
        raise InvalidDomainError("Formato de domínio inválido.")

    cleaned = remove_www_prefix(clean_domain(raw))
    if not cleaned:
        raise InvalidDomainError("Não foi possível extrair um domínio válido da entrada.")

    # Rejeita literais IPv4 / IPv6
    try:
        ipaddress.ip_address(cleaned.strip("[]"))
        raise InvalidDomainError("Endereços IP não são aceitos; informe um nome de domínio.")
    except ValueError:
        pass

    # Converte IDN (Unicode) para ASCII/Punycode
    try:
        ascii_domain = cleaned.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise InvalidDomainError("Domínio internacionalizado (IDN) inválido.") from exc

    if len(ascii_domain) > 253 or "." not in ascii_domain:
        raise InvalidDomainError("Formato de domínio inválido.")

    labels = ascii_domain.split(".")
    if len(labels) < 2:
        raise InvalidDomainError("O domínio deve conter pelo menos um sufixo público (TLD).")

    tld = labels[-1]
    if tld in _RESERVED_TLDS or ascii_domain in _RESERVED_TLDS:
        raise InvalidDomainError("Domínios internos ou reservados não são permitidos.")

    if tld.isdigit() or len(tld) < 2:
        raise InvalidDomainError("Sufixo de domínio (TLD) inválido.")

    for label in labels:
        if not label or len(label) > 63 or not _LABEL_RE.match(label):
            raise InvalidDomainError(f"Rótulo de domínio inválido: '{label}'.")

    registered = extract_registered_domain(ascii_domain)
    return NormalizedDomain(domain=ascii_domain, registered_domain=registered)

"""Construção do prompt estruturado de 7 seções estritamente conforme `llm-exploration/data/test-prompt.py`."""

from __future__ import annotations

from typing import Any, Mapping

from app.pipeline.constants import SYSTEM_INSTRUCTION


def fmt_bool(val: Any) -> str:
    """Converte valores booleanos/strings para sim/não (`llm-exploration/data/test-prompt.py`, linhas 19-23)."""
    if isinstance(val, str):
        val = val.strip().lower() == "true"
    return "yes" if val else "no"


def fmt_float(val: Any, decimals: int = 4) -> str:
    """Formata float arredondado com `decimals` casas decimais (`llm-exploration/data/test-prompt.py`, linhas 25-29)."""
    try:
        return str(round(float(val), decimals))
    except (ValueError, TypeError):
        return "0"


def fmt_int(val: Any) -> str:
    """Formata valor numérico como inteiro truncado (`llm-exploration/data/test-prompt.py`, linhas 31-35)."""
    try:
        return str(int(float(val)))
    except (ValueError, TypeError):
        return "0"


def build_structured_prompt(
    row_or_domain: Mapping[str, Any] | str,
    features: Mapping[str, Any] | None = None,
) -> str:
    """
    Constrói prompt estruturado com tags de campo estritamente conforme
    `build_structured_prompt` em `llm-exploration/data/test-prompt.py` (linhas 40-124):

    [name]: example.com
    [entropy]: 3.24
    [whois]: present=yes | lifetime=13.3d active=12.3d  (ou [whois]: present=no)
    [risk]: ccr=0.863 cca=0.863 country=yes
    [dns]: A=1 AAAA=0 MX=5 NS=2 CNAME=0 IPs=1 ASNs=1 a_missing=no mx_missing=no
    [ttl]: a_med=0.0 a_std=0.0 a_distinct=0 mx_med=1800.0 aaaa_med=0.0
    [soa]: missing=no refresh=43200 retry=3600 min=3601 expire_len=6 serial_len=10 med=3601.0 std=3601.0 distinct=1
    """
    if isinstance(row_or_domain, Mapping) and features is None:
        row: dict[str, Any] = dict(row_or_domain)
    else:
        row = dict(features or {})
        row.setdefault("name", str(row_or_domain))

    lines: list[str] = []

    # [name]
    lines.append(f"[name]: {row['name']}")

    # [entropy]
    lines.append(f"[entropy]: {fmt_float(row.get('lex_entropy', 0))}")

    # [whois] — só inclui datas se o whois estiver presente
    raw_whois = row.get("has_whois", False)
    whois_present = fmt_bool(raw_whois)
    del whois_present
    # CORREÇÃO: has_whois é 1.0/0.0 (float), não string
    is_whois = bool(float(raw_whois)) if raw_whois is not None else False

    if is_whois:
        lifetime = fmt_float(row.get("lifetime", 0), 2)
        active = fmt_float(row.get("active_time", 0), 2)
        lines.append(f"[whois]: present=yes | lifetime={lifetime}d active={active}d")
    else:
        lines.append("[whois]: present=no")

    # [risk] — ratios de país/ASN
    has_country = fmt_bool(row.get("has_country", False))
    ccr = fmt_float(row.get("CCR", 0))
    cca = fmt_float(row.get("CCA", 0))
    lines.append(f"[risk]: ccr={ccr} cca={cca} country={has_country}")

    # [dns] — contagens de registros
    a_count = fmt_int(row.get("A Count", 0))
    aaaa_count = fmt_int(row.get("AAAA Count", 0))
    mx_count = fmt_int(row.get("MX Count", 0))
    ns_count = fmt_int(row.get("NS Count", 0))
    cname = fmt_int(row.get("CNAME Count", 0))
    ip_count = fmt_int(row.get("IP Count", 0))
    asn_count = fmt_int(row.get("ASN Count", 0))
    a_miss = fmt_bool(row.get("A Missing", 0))
    mx_miss = fmt_bool(row.get("MX Missing", 0))
    lines.append(
        f"[dns]: A={a_count} AAAA={aaaa_count} MX={mx_count} NS={ns_count} "
        f"CNAME={cname} IPs={ip_count} ASNs={asn_count} "
        f"a_missing={a_miss} mx_missing={mx_miss}"
    )

    # [ttl] — comportamento de cache
    a_med = fmt_float(row.get("A Medium TTL", 0), 1)
    a_std = fmt_float(row.get("A TTL Standard Deviation", 0), 1)
    mx_med = fmt_float(row.get("MX Medium TTL", 0), 1)
    aaaa_med = fmt_float(row.get("AAAA Medium TTL", 0), 1)
    a_ttlc = fmt_int(row.get("A TTL Count", 0))
    lines.append(
        f"[ttl]: a_med={a_med} a_std={a_std} a_distinct={a_ttlc} "
        f"mx_med={mx_med} aaaa_med={aaaa_med}"
    )

    # [soa] — parâmetros SOA
    soa_miss = fmt_bool(row.get("SOA Missing", 0))
    soa_refresh = fmt_int(row.get("SOA Refresh", 0))
    soa_retry = fmt_int(row.get("SOA Retry", 0))
    soa_min = fmt_int(row.get("SOA Minimum", 0))
    soa_exp_len = fmt_int(row.get("SOA Expire Length", 0))
    soa_ser_len = fmt_int(row.get("SOA Serial Length", 0))
    soa_med = fmt_float(row.get("SOA Medium TTL", 0), 1)
    soa_std = fmt_float(row.get("SOA TTL Standard Deviation", 0), 1)
    soa_ttlc = fmt_int(row.get("SOA TTL Count", 0))
    lines.append(
        f"[soa]: missing={soa_miss} refresh={soa_refresh} retry={soa_retry} "
        f"min={soa_min} expire_len={soa_exp_len} serial_len={soa_ser_len} "
        f"med={soa_med} std={soa_std} distinct={soa_ttlc}"
    )

    return "\n".join(lines)


def format_llm_chat_input(structured_prompt: str, tokenizer: Any | None = None) -> str:
    """
    Aplica a `SYSTEM_INSTRUCTION` e o `apply_chat_template` conforme `TextInferenceDataset`
    em `esemble/multimodal.py` (linhas 60-66).
    """
    user_content = f"{SYSTEM_INSTRUCTION}\n\n{structured_prompt}"
    messages = [{"role": "user", "content": user_content}]
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return user_content

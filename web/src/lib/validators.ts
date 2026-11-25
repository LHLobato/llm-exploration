export function extractCleanDomain(raw: string): string {
  const trimmed = (raw || '').trim().replace(/^["']+|["']+$/g, '');
  if (!trimmed) return '';
  if (/[\s@*,]/.test(trimmed)) return '';

  let candidate = trimmed;
  if (!/^(https?:\/\/|\/\/)/i.test(candidate)) {
    candidate = '//' + candidate;
  }

  try {
    const url = new URL(candidate, 'http://placeholder.local');
    let host = (url.hostname || '').toLowerCase().replace(/\.$/, '');
    if (host.startsWith('www.')) {
      host = host.slice(4);
    }
    return host;
  } catch {
    return '';
  }
}

export function validateDomainInput(raw: string): { valid: boolean; cleaned: string; error?: string } {
  if (!raw.trim()) {
    return { valid: false, cleaned: '', error: 'Informe um domínio para análise.' };
  }
  if (/[\s@*,]/.test(raw.trim())) {
    return {
      valid: false,
      cleaned: '',
      error: 'Informe apenas um domínio (sem espaços, e-mail ou caracteres curinga).',
    };
  }
  const cleaned = extractCleanDomain(raw);
  if (!cleaned || !cleaned.includes('.')) {
    return {
      valid: false,
      cleaned,
      error: 'Formato inválido. Exemplo válido: moneysavingcentral.co.uk',
    };
  }
  if (/^\d{1,3}(\.\d{1,3}){3}$/.test(cleaned) || cleaned.includes(':')) {
    return {
      valid: false,
      cleaned,
      error: 'Endereços IP literais não são aceitos; informe um nome de domínio.',
    };
  }
  return { valid: true, cleaned };
}

export function calculateAgeYears(birthDateIso: string): number | null {
  if (!birthDateIso) return null;
  const parts = birthDateIso.split('-').map(Number);
  if (parts.length !== 3 || parts.some(isNaN)) return null;
  const [year, month, day] = parts;
  const today = new Date();
  let age = today.getFullYear() - year;
  const m = today.getMonth() + 1 - month;
  if (m < 0 || (m === 0 && today.getDate() < day)) {
    age--;
  }
  return age;
}

export function formatPredictionLabel(pred: 'malicious' | 'benign' | string | null | undefined): string {
  if (pred === 'malicious') return 'MALICIOSO';
  if (pred === 'benign') return 'LEGÍTIMO';
  return 'INDISPONÍVEL';
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return '—';
  try {
    return new Date(iso).toLocaleString('pt-BR');
  } catch {
    return iso;
  }
}

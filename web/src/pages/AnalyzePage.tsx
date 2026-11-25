import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { AlertCircle, KeyRound, Search, Shield, Zap } from 'lucide-react';
import { domainsApi } from '../api/client';
import type { DomainAnalysisResponse } from '../api/types';
import { useAuth } from '../auth/AuthContext';
import { DomainResultView } from '../components/DomainResultView';
import { validateDomainInput } from '../lib/validators';

const SAMPLE_DOMAINS = [
  'moneysavingcentral.co.uk',
  'gemini.google.com',
  'music.youtube.com',
  'fr7ehgd99x8z7q1.duckdns.org',
];

export const AnalyzePage: React.FC = () => {
  const { me, sessionApiKey, setSessionApiKey, refreshMe } = useAuth();
  const navigate = useNavigate();

  const [rawInput, setRawInput] = useState('');
  const [authChannel, setAuthChannel] = useState<'jwt' | 'api_key'>('jwt');
  const [bypassCache, setBypassCache] = useState(false);
  const [loading, setLoading] = useState(false);
  const [stageIdx, setStageIdx] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<DomainAnalysisResponse | null>(null);

  const validation = rawInput ? validateDomainInput(rawInput) : null;

  const loadingStages = [
    '1/3 · Coletando registros DNS (A, AAAA, MX, NS, CNAME, SOA) e WHOIS/CCR/CCA...',
    '2/3 · Extraindo atributos, gerando imagem GADF e construindo prompt enriquecido...',
    '3/3 · Calculando predição nos modelos de inspeção...',
  ];

  const runAnalysis = async (targetInput: string) => {
    const check = validateDomainInput(targetInput);
    if (!check.valid) {
      setError(check.error || 'Domínio inválido.');
      return;
    }
    if (authChannel === 'api_key' && !sessionApiKey.trim()) {
      setError('Informe sua chave dmd_... no campo X-API-Key ou selecione o modo Sessão JWT.');
      return;
    }

    setError(null);
    setLoading(true);
    setStageIdx(0);

    const timer1 = setTimeout(() => setStageIdx(1), 650);
    const timer2 = setTimeout(() => setStageIdx(2), 1350);

    try {
      const analysis = await domainsApi.analyzeDomain(targetInput.trim(), {
        bypassCache,
        explicitApiKey: authChannel === 'api_key' ? sessionApiKey.trim() : undefined,
      });
      setResult(analysis);
      refreshMe();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Falha ao analisar domínio.');
    } finally {
      clearTimeout(timer1);
      clearTimeout(timer2);
      setLoading(false);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    runAnalysis(rawInput);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: 12,
        }}
      >
        <div>
          <h1 style={{ margin: 0, fontSize: 22 }}>Analisador de Domínios</h1>
          <p style={{ margin: '4px 0 0', fontSize: 13.5, color: 'var(--text-secondary)' }}>
            Inspeção em tempo real de registros DNS, WHOIS, risco geográfico/ASN e predição automatizada.
          </p>
        </div>
      </div>

      {me && !me.has_active_key && authChannel === 'jwt' && (
        <div className="card card-red">
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              flexWrap: 'wrap',
              gap: 14,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
              <KeyRound size={22} color="var(--red-400)" />
              <div>
                <div style={{ fontWeight: 700, fontSize: 15 }}>Chave de API Necessária</div>
                <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
                  Para executar predições pela interface web ou via API, gere uma chave ativa no painel.
                </div>
              </div>
            </div>
            <button type="button" onClick={() => navigate('/dashboard')} className="btn btn-green">
              Ir ao Painel e Gerar Chave
            </button>
          </div>
        </div>
      )}

      <form onSubmit={handleSubmit} className="card">
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 12,
            marginBottom: 14,
          }}
        >
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button
              type="button"
              onClick={() => setAuthChannel('jwt')}
              className={`tab-btn ${authChannel === 'jwt' ? 'active' : ''}`}
            >
              <Shield size={13} style={{ verticalAlign: 'middle', marginRight: 5 }} />
              Autenticação: Bearer JWT (Web)
            </button>
            <button
              type="button"
              onClick={() => setAuthChannel('api_key')}
              className={`tab-btn ${authChannel === 'api_key' ? 'active' : ''}`}
            >
              <KeyRound size={13} style={{ verticalAlign: 'middle', marginRight: 5 }} />
              Autenticação: Cabeçalho X-API-Key
            </button>
          </div>

          <label
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 8,
              fontSize: 12.5,
              color: 'var(--text-secondary)',
              cursor: 'pointer',
            }}
          >
            <input
              type="checkbox"
              checked={bypassCache}
              onChange={(e) => setBypassCache(e.target.checked)}
            />
            Ignorar cache (<code className="mono">bypass_cache=true</code>)
          </label>
        </div>

        {authChannel === 'api_key' && (
          <div className="field">
            <label>Chave Explícita (<code className="mono">X-API-Key</code>)</label>
            <input
              type="password"
              className="input mono"
              placeholder="dmd_xxxxxxxx_..."
              value={sessionApiKey}
              onChange={(e) => setSessionApiKey(e.target.value)}
            />
          </div>
        )}

        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
          <div style={{ flex: 1, minWidth: 240 }}>
            <input
              type="text"
              className={`input mono ${validation && !validation.valid ? 'input-error' : ''}`}
              style={{ fontSize: 15, padding: '13px 15px' }}
              placeholder="Digite um domínio ou URL (ex.: moneysavingcentral.co.uk)"
              value={rawInput}
              onChange={(e) => setRawInput(e.target.value)}
              disabled={loading}
            />
          </div>
          <button
            type="submit"
            disabled={loading || (authChannel === 'jwt' && !me?.has_active_key)}
            className="btn btn-green"
            style={{ padding: '12px 22px', fontSize: 14.5 }}
          >
            <Search size={17} />
            {loading ? 'Analisando...' : 'Executar Predição'}
          </button>
        </div>

        {validation && (
          <div style={{ marginTop: 8, fontSize: 12.5 }}>
            {validation.valid ? (
              <span style={{ color: 'var(--green-400)' }}>
                Domínio normalizado para análise: <strong className="mono">{validation.cleaned}</strong>
              </span>
            ) : (
              <span style={{ color: 'var(--red-400)' }}>{validation.error}</span>
            )}
          </div>
        )}

        <div
          style={{
            marginTop: 14,
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            flexWrap: 'wrap',
            fontSize: 12,
          }}
        >
          <span style={{ color: 'var(--text-secondary)' }}>Exemplos rápidos:</span>
          {SAMPLE_DOMAINS.map((sample) => (
            <button
              key={sample}
              type="button"
              disabled={loading}
              onClick={() => {
                setRawInput(sample);
                runAnalysis(sample);
              }}
              className="badge badge-dark mono"
              style={{ cursor: 'pointer' }}
            >
              <Zap size={11} color="var(--green-400)" />
              {sample}
            </button>
          ))}
        </div>
      </form>

      {error && (
        <div className="alert alert-red">
          <AlertCircle size={17} style={{ flexShrink: 0, marginTop: 1 }} />
          <span>{error}</span>
        </div>
      )}

      {loading && (
        <div className="card card-green pulse" style={{ textAlign: 'center', padding: 32 }}>
          <div style={{ fontSize: 15, fontWeight: 700, color: 'var(--green-400)', marginBottom: 8 }}>
            Processando Inspeção do Domínio...
          </div>
          <div className="mono" style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
            {loadingStages[stageIdx]}
          </div>
        </div>
      )}

      {!loading && result && <DomainResultView result={result} />}
    </div>
  );
};

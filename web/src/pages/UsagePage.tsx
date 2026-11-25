import React, { useCallback, useEffect, useState } from 'react';
import { Activity, Eye, RefreshCw, X } from 'lucide-react';
import { domainsApi, keysApi } from '../api/client';
import type { DomainAnalysisResponse, UsageResponse } from '../api/types';
import { DomainResultView } from '../components/DomainResultView';
import { formatDateTime, formatPredictionLabel } from '../lib/validators';

export const UsagePage: React.FC = () => {
  const [usage, setUsage] = useState<UsageResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [selectedAnalysis, setSelectedAnalysis] = useState<DomainAnalysisResponse | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchUsage = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await keysApi.getUsage(50, 0);
      setUsage(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Erro ao carregar histórico de uso.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchUsage();
  }, [fetchUsage]);

  const inspectAnalysis = async (analysisId: string | null) => {
    if (!analysisId) return;
    setLoadingDetail(true);
    setError(null);
    try {
      const detail = await domainsApi.getAnalysisById(analysisId);
      setSelectedAnalysis(detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Não foi possível carregar os detalhes.');
    } finally {
      setLoadingDetail(false);
    }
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
          <h1 style={{ margin: 0, fontSize: 22 }}>Histórico de Predições &amp; Cotas</h1>
          <p style={{ margin: '4px 0 0', fontSize: 13.5, color: 'var(--text-secondary)' }}>
            Auditoria de requisições vinculadas à sua conta e consumo das cotas de taxa.
          </p>
        </div>

        <button type="button" onClick={fetchUsage} className="btn btn-ghost">
          <RefreshCw size={15} />
          Atualizar
        </button>
      </div>

      {error && <div className="alert alert-red">{error}</div>}

      {usage && (
        <>
          <div className="grid-4">
            <div className="card">
              <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>Consultas Recentes</div>
              <div className="mono" style={{ fontSize: 26, fontWeight: 800, marginTop: 6 }}>
                {usage.metrics.total_recent_requests}
              </div>
            </div>

            <div className="card card-green">
              <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                Predições Legítimas
              </div>
              <div
                className="mono"
                style={{ fontSize: 26, fontWeight: 800, marginTop: 6, color: 'var(--green-400)' }}
              >
                {usage.metrics.benign_count}
              </div>
            </div>

            <div className="card card-red">
              <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                Predições Maliciosas
              </div>
              <div
                className="mono"
                style={{ fontSize: 26, fontWeight: 800, marginTop: 6, color: 'var(--red-400)' }}
              >
                {usage.metrics.malicious_count}
              </div>
            </div>

            <div className="card">
              <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>Latência Média</div>
              <div className="mono" style={{ fontSize: 26, fontWeight: 800, marginTop: 6 }}>
                {usage.metrics.avg_latency_ms} <span style={{ fontSize: 13 }}>ms</span>
              </div>
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13, marginBottom: 8 }}>
                <span>Cota por Minuto</span>
                <span className="mono">
                  {usage.quota.used_last_minute} / {usage.quota.limit_per_minute}
                </span>
              </div>
              <div className="progress-track">
                <div
                  className="progress-fill-green"
                  style={{
                    width: `${Math.min(
                      100,
                      (usage.quota.used_last_minute / Math.max(1, usage.quota.limit_per_minute)) * 100
                    )}%`,
                  }}
                />
              </div>
            </div>

            <div className="card">
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13, marginBottom: 8 }}>
                <span>Cota Diária</span>
                <span className="mono">
                  {usage.quota.used_today} / {usage.quota.limit_per_day}
                </span>
              </div>
              <div className="progress-track">
                <div
                  className="progress-fill-green"
                  style={{
                    width: `${Math.min(
                      100,
                      (usage.quota.used_today / Math.max(1, usage.quota.limit_per_day)) * 100
                    )}%`,
                  }}
                />
              </div>
            </div>
          </div>

          <div className="card">
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 14 }}>
              <Activity size={17} color="var(--green-400)" />
              <h3 style={{ margin: 0, fontSize: 15.5 }}>Registro de Análises Realizadas</h3>
            </div>

            {loading ? (
              <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>Carregando...</div>
            ) : usage.history.length === 0 ? (
              <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
                Nenhuma consulta registrada ainda.
              </div>
            ) : (
              <div style={{ overflowX: 'auto' }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Data/Hora</th>
                      <th>Domínio</th>
                      <th>Predição</th>
                      <th>Score</th>
                      <th>Canal</th>
                      <th>Cache</th>
                      <th>Latência</th>
                      <th>Ação</th>
                    </tr>
                  </thead>
                  <tbody>
                    {usage.history.map((item) => {
                      const isMal = item.verdict === 'malicious';
                      return (
                        <tr key={item.id}>
                          <td className="mono">{formatDateTime(item.created_at)}</td>
                          <td className="mono" style={{ fontWeight: 600 }}>
                            {item.domain}
                          </td>
                          <td>
                            <span className={`badge ${isMal ? 'badge-red' : 'badge-green'}`}>
                              {formatPredictionLabel(item.verdict)}
                            </span>
                          </td>
                          <td className="mono">
                            {item.score !== null ? `${(item.score * 100).toFixed(2)}%` : '—'}
                          </td>
                          <td className="mono">{item.channel.toUpperCase()}</td>
                          <td>{item.cached ? 'HIT' : 'MISS'}</td>
                          <td className="mono">{item.latency_ms} ms</td>
                          <td>
                            {item.analysis_id && (
                              <button
                                type="button"
                                disabled={loadingDetail}
                                onClick={() => inspectAnalysis(item.analysis_id)}
                                className="btn btn-ghost"
                                style={{ padding: '5px 10px', fontSize: 12 }}
                              >
                                <Eye size={13} />
                                Detalhes
                              </button>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}

      {selectedAnalysis && (
        <div className="modal-backdrop" role="dialog" aria-modal="true">
          <div className="modal-box modal-box-wide">
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                marginBottom: 16,
              }}
            >
              <h2 style={{ margin: 0, fontSize: 18 }}>
                Detalhes da Predição — <span className="mono">{selectedAnalysis.domain}</span>
              </h2>
              <button
                type="button"
                onClick={() => setSelectedAnalysis(null)}
                className="btn btn-red"
                style={{ padding: '6px 12px' }}
              >
                <X size={16} /> Fechar
              </button>
            </div>
            <DomainResultView result={selectedAnalysis} />
          </div>
        </div>
      )}
    </div>
  );
};

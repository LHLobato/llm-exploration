import React, { useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { AlertCircle, ArrowLeft, Lock, Mail, Moon, RefreshCw, Shield, Sun } from 'lucide-react';
import { authApi } from '../api/client';
import { useAuth } from '../auth/AuthContext';
import { OtpInput } from '../components/OtpInput';

export const LoginPage: React.FC = () => {
  const { establishSession, theme, toggleTheme } = useAuth();
  const navigate = useNavigate();

  const [step, setStep] = useState<'credentials' | 'otp'>('credentials');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [otp, setOtp] = useState('');
  const [cooldown, setCooldown] = useState(0);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<string | null>(null);

  useEffect(() => {
    if (cooldown <= 0) return;
    const t = setInterval(() => setCooldown((c) => Math.max(0, c - 1)), 1000);
    return () => clearInterval(t);
  }, [cooldown]);

  const handleCredentialsSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setInfo(null);
    setSubmitting(true);
    try {
      await authApi.loginStep1(email.trim(), password);
      setStep('otp');
      setCooldown(60);
      setInfo('Código OTP de 6 dígitos enviado para seu e-mail.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Falha ao validar credenciais.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleOtpSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (otp.length !== 6) {
      setError('Digite os 6 dígitos do código OTP.');
      return;
    }
    setError(null);
    setSubmitting(true);
    try {
      const session = await authApi.verifyLoginOtp(email.trim(), otp);
      await establishSession(session);
      navigate('/analyze');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Código OTP inválido.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleResend = async () => {
    setError(null);
    setInfo(null);
    try {
      const res = await authApi.resendOtp(email.trim(), 'login');
      setCooldown(res.cooldown_seconds || 60);
      setInfo('Um novo código OTP foi enviado para seu e-mail.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Aguarde antes de reenviar o OTP.');
    }
  };

  return (
    <div className="auth-shell">
      <div className="auth-card">
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 10,
            marginBottom: 20,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <div
              style={{
                width: 38,
                height: 38,
                borderRadius: 10,
                background: 'var(--green-bg)',
                border: '1px solid var(--green-border)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
              }}
            >
              <Shield size={21} color="var(--green-400)" />
            </div>
            <div>
              <h1 style={{ margin: 0, fontSize: 18 }}>Domain Scanner</h1>
              <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                Autenticação em 2 Etapas (Senha + OTP)
              </div>
            </div>
          </div>

          <button
            type="button"
            onClick={toggleTheme}
            className="btn btn-ghost"
            style={{ padding: '6px 10px', fontSize: 12 }}
            title="Alternar tema"
          >
            {theme === 'dark' ? <Sun size={14} /> : <Moon size={14} />}
            {theme === 'dark' ? 'Modo Claro' : 'Modo Escuro'}
          </button>
        </div>

        {error && (
          <div className="alert alert-red">
            <AlertCircle size={17} style={{ flexShrink: 0, marginTop: 1 }} />
            <span>{error}</span>
          </div>
        )}

        {info && (
          <div className="alert alert-green">
            <span>{info}</span>
          </div>
        )}

        {step === 'credentials' ? (
          <form onSubmit={handleCredentialsSubmit}>
            <div className="field">
              <label>E-mail Cadastrado</label>
              <input
                type="email"
                required
                className="input"
                placeholder="voce@exemplo.com"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
              />
            </div>

            <div className="field">
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <label>Senha</label>
                <Link to="/forgot-password" style={{ fontSize: 12 }}>
                  Esqueceu a senha?
                </Link>
              </div>
              <input
                type="password"
                required
                className="input"
                placeholder="••••••••••••"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
              />
            </div>

            <button
              type="submit"
              disabled={submitting}
              className="btn btn-green"
              style={{ width: '100%', marginTop: 6 }}
            >
              <Lock size={16} />
              {submitting ? 'Validando...' : 'Continuar e Enviar OTP'}
            </button>

            <div
              style={{
                marginTop: 20,
                textAlign: 'center',
                fontSize: 13,
                color: 'var(--text-secondary)',
              }}
            >
              Ainda não possui conta? <Link to="/signup">Criar conta agora</Link>
            </div>
          </form>
        ) : (
          <form onSubmit={handleOtpSubmit}>
            <p style={{ fontSize: 13.5, color: 'var(--text-secondary)', marginTop: 0 }}>
              Insira o código de 6 dígitos enviado para <strong className="mono">{email}</strong>:
            </p>

            <OtpInput value={otp} onChange={setOtp} disabled={submitting} />

            <button
              type="submit"
              disabled={submitting || otp.length !== 6}
              className="btn btn-green"
              style={{ width: '100%', marginTop: 8 }}
            >
              <Mail size={16} />
              {submitting ? 'Confirmando OTP...' : 'Confirmar OTP e Entrar'}
            </button>

            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                marginTop: 16,
              }}
            >
              <button
                type="button"
                onClick={() => {
                  setStep('credentials');
                  setOtp('');
                  setError(null);
                }}
                className="btn btn-ghost"
                style={{ padding: '7px 12px', fontSize: 12.5 }}
              >
                <ArrowLeft size={14} />
                Voltar
              </button>

              <button
                type="button"
                disabled={cooldown > 0}
                onClick={handleResend}
                className="btn btn-ghost"
                style={{ padding: '7px 12px', fontSize: 12.5 }}
              >
                <RefreshCw size={14} />
                {cooldown > 0 ? `Reenviar (${cooldown}s)` : 'Reenviar OTP'}
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  );
};

import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { AlertCircle, ArrowLeft, KeyRound, Moon, Sun } from 'lucide-react';
import { authApi } from '../api/client';
import { useAuth } from '../auth/AuthContext';
import { OtpInput } from '../components/OtpInput';

export const ForgotPasswordPage: React.FC = () => {
  const { theme, toggleTheme } = useAuth();
  const navigate = useNavigate();
  const [step, setStep] = useState<'request' | 'verify'>('request');
  const [email, setEmail] = useState('');
  const [otp, setOtp] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<string | null>(null);

  const handleRequestReset = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      await authApi.requestPasswordReset(email.trim());
      setStep('verify');
      setInfo('Se o e-mail estiver cadastrado, um código OTP de 6 dígitos foi enviado.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Erro ao solicitar redefinição.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleVerifyReset = async (e: React.FormEvent) => {
    e.preventDefault();
    if (otp.length !== 6) {
      setError('Informe o código OTP de 6 dígitos.');
      return;
    }
    if (newPassword.length < 12) {
      setError('A nova senha deve conter no mínimo 12 caracteres.');
      return;
    }
    setError(null);
    setSubmitting(true);
    try {
      await authApi.verifyPasswordReset(email.trim(), otp, newPassword);
      navigate('/login');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Falha ao redefinir senha.');
    } finally {
      setSubmitting(false);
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
            marginBottom: 18,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <KeyRound size={22} color="var(--green-400)" />
            <h1 style={{ margin: 0, fontSize: 18 }}>Recuperar Senha</h1>
          </div>
          <button
            type="button"
            onClick={toggleTheme}
            className="btn btn-ghost"
            style={{ padding: '6px 10px', fontSize: 12 }}
          >
            {theme === 'dark' ? <Sun size={14} /> : <Moon size={14} />}
            {theme === 'dark' ? 'Claro' : 'Escuro'}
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

        {step === 'request' ? (
          <form onSubmit={handleRequestReset}>
            <div className="field">
              <label>E-mail da Conta</label>
              <input
                type="email"
                required
                className="input"
                placeholder="voce@exemplo.com"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
              />
            </div>
            <button type="submit" disabled={submitting} className="btn btn-green" style={{ width: '100%' }}>
              {submitting ? 'Enviando...' : 'Enviar Código OTP de Recuperação'}
            </button>
          </form>
        ) : (
          <form onSubmit={handleVerifyReset}>
            <label style={{ fontSize: 13, color: 'var(--text-secondary)' }}>Código OTP</label>
            <OtpInput value={otp} onChange={setOtp} disabled={submitting} />

            <div className="field">
              <label>Nova Senha (mínimo 12 caracteres)</label>
              <input
                type="password"
                required
                minLength={12}
                className="input"
                placeholder="NovaSenhaForte!123"
                value={newPassword}
                onChange={(e) => setNewPassword(e.target.value)}
              />
            </div>

            <button type="submit" disabled={submitting} className="btn btn-green" style={{ width: '100%' }}>
              {submitting ? 'Atualizando...' : 'Confirmar OTP e Redefinir Senha'}
            </button>
          </form>
        )}

        <div style={{ marginTop: 18, textAlign: 'center', fontSize: 13 }}>
          <Link to="/login" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <ArrowLeft size={14} /> Voltar ao Login
          </Link>
        </div>
      </div>
    </div>
  );
};

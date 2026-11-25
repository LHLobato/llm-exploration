import React, { useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { AlertCircle, ArrowLeft, Moon, RefreshCw, Shield, Sun, UserPlus } from 'lucide-react';
import { authApi } from '../api/client';
import { useAuth } from '../auth/AuthContext';
import { OtpInput } from '../components/OtpInput';
import { calculateAgeYears } from '../lib/validators';

export const SignupPage: React.FC = () => {
  const { establishSession, theme, toggleTheme } = useAuth();
  const navigate = useNavigate();

  const [step, setStep] = useState<'form' | 'otp'>('form');
  const [username, setUsername] = useState('');
  const [firstName, setFirstName] = useState('');
  const [lastName, setLastName] = useState('');
  const [birthDate, setBirthDate] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [otp, setOtp] = useState('');
  const [cooldown, setCooldown] = useState(0);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<string | null>(null);

  const age = calculateAgeYears(birthDate);

  useEffect(() => {
    if (cooldown <= 0) return;
    const t = setInterval(() => setCooldown((c) => Math.max(0, c - 1)), 1000);
    return () => clearInterval(t);
  }, [cooldown]);

  const handleSignup = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setInfo(null);

    if (!/^[a-zA-Z0-9_]{3,30}$/.test(username.trim())) {
      setError('Username deve conter de 3 a 30 caracteres (letras, números ou _).');
      return;
    }
    if (password.length < 12) {
      setError('A senha deve possuir pelo menos 12 caracteres.');
      return;
    }

    setSubmitting(true);
    try {
      const res = await authApi.signup({
        username: username.trim(),
        first_name: firstName.trim(),
        last_name: lastName.trim(),
        birth_date: birthDate,
        email: email.trim(),
        password,
      });
      setStep('otp');
      setCooldown(60);
      setInfo(`Código OTP enviado para ${res.email}. Verifique sua caixa de entrada.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Erro ao iniciar cadastro.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleVerifyOtp = async (e: React.FormEvent) => {
    e.preventDefault();
    if (otp.length !== 6) {
      setError('Informe os 6 dígitos do código OTP.');
      return;
    }
    setError(null);
    setSubmitting(true);
    try {
      const session = await authApi.verifySignupOtp(email.trim(), otp);
      await establishSession(session);
      navigate('/dashboard');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Código OTP inválido.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleResend = async () => {
    setError(null);
    try {
      const res = await authApi.resendOtp(email.trim(), 'signup');
      setCooldown(res.cooldown_seconds || 60);
      setInfo('Novo código OTP enviado para seu e-mail.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Aguarde o tempo de recarga.');
    }
  };

  return (
    <div className="auth-shell">
      <div className="auth-card" style={{ maxWidth: 500 }}>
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
              <h1 style={{ margin: 0, fontSize: 18 }}>Criar Conta — Domain Scanner</h1>
              <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                Geração de chaves de API requer idade mínima de 18 anos
              </div>
            </div>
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

        {step === 'form' ? (
          <form onSubmit={handleSignup}>
            <div className="grid-2">
              <div className="field">
                <label>Nome</label>
                <input
                  type="text"
                  required
                  className="input"
                  placeholder="Luis"
                  value={firstName}
                  onChange={(e) => setFirstName(e.target.value)}
                />
              </div>
              <div className="field">
                <label>Sobrenome</label>
                <input
                  type="text"
                  required
                  className="input"
                  placeholder="Lobato"
                  value={lastName}
                  onChange={(e) => setLastName(e.target.value)}
                />
              </div>
            </div>

            <div className="grid-2">
              <div className="field">
                <label>Username</label>
                <input
                  type="text"
                  required
                  className="input mono"
                  placeholder="luis_lobato"
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                />
              </div>
              <div className="field">
                <label>Data de Nascimento</label>
                <input
                  type="date"
                  required
                  className="input"
                  value={birthDate}
                  onChange={(e) => setBirthDate(e.target.value)}
                />
              </div>
            </div>

            {age !== null && age < 18 && (
              <div className="alert alert-red">
                <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 1 }} />
                <span>
                  Idade calculada: {age} anos. Contas de menores de 18 anos não têm permissão para
                  emitir chaves de API ou consultar domínios.
                </span>
              </div>
            )}

            <div className="field">
              <label>E-mail</label>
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
              <label>Senha (mínimo de 12 caracteres)</label>
              <input
                type="password"
                required
                minLength={12}
                className="input"
                placeholder="StrongPassword!123"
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
              <UserPlus size={16} />
              {submitting ? 'Enviando OTP...' : 'Cadastrar e Receber OTP'}
            </button>

            <div
              style={{
                marginTop: 18,
                textAlign: 'center',
                fontSize: 13,
                color: 'var(--text-secondary)',
              }}
            >
              Já possui conta? <Link to="/login">Entrar</Link>
            </div>
          </form>
        ) : (
          <form onSubmit={handleVerifyOtp}>
            <p style={{ fontSize: 13.5, color: 'var(--text-secondary)', marginTop: 0 }}>
              Digite o código de 6 dígitos enviado para <strong className="mono">{email}</strong>{' '}
              para concluir a criação do perfil:
            </p>

            <OtpInput value={otp} onChange={setOtp} disabled={submitting} />

            <button
              type="submit"
              disabled={submitting || otp.length !== 6}
              className="btn btn-green"
              style={{ width: '100%', marginTop: 8 }}
            >
              {submitting ? 'Ativando conta...' : 'Validar OTP e Concluir Cadastro'}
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
                  setStep('form');
                  setOtp('');
                  setError(null);
                }}
                className="btn btn-ghost"
                style={{ padding: '7px 12px', fontSize: 12.5 }}
              >
                <ArrowLeft size={14} />
                Editar Dados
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

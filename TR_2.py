import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

num = [1]
den = [1, 3, 2]
system = signal.TransferFunction(num, den)

omegas = np.logspace(-1, 2, 40) 
A_sim = []
phi_sim = []

for w0 in omegas:
    T = 2 * np.pi / w0
    t = np.linspace(0, 15*T + 5, 20000) 
    u = np.sin(w0 * t)
    
    t_out, y_out, _ = signal.lsim(system, u, t)
    
    mask = t > (t[-1] - 2*T)
    y_s = y_out[mask]
    u_s = u[mask]
    t_s = t[mask]
    
    A = (np.max(y_s) - np.min(y_s)) / 2
    
    idx_y = np.argmax(y_s)
    idx_u = np.argmax(u_s)
    dt = t_s[idx_y] - t_s[idx_u]
    
    phi = -(dt * w0)
    phi = np.arctan2(np.sin(phi), np.cos(phi))
    if phi > 0: phi -= 2*np.pi
    
    A_sim.append(A)
    phi_sim.append(phi)

w_anal, h_anal = signal.freqs(num, den, worN=np.logspace(-1, 2, 500))

plt.figure(figsize=(10, 10))

plt.subplot(2, 1, 1)
plt.plot(h_anal.real, h_anal.imag, 'b-', label='Analityczna')
plt.plot(np.array(A_sim)*np.cos(phi_sim), np.array(A_sim)*np.sin(phi_sim), 'ro', ms=4, label='Symulacja')
plt.axhline(0, color='black', lw=1)
plt.axvline(0, color='black', lw=1)
plt.title('Charakterystyka Nyquista')
plt.xlabel('Re')
plt.ylabel('Im')
plt.legend()
plt.grid(True)

plt.subplot(2, 1, 2)
plt.semilogx(w_anal, np.degrees(np.angle(h_anal)), 'b-', label='Analityczna')
plt.semilogx(omegas, np.degrees(phi_sim), 'ro', ms=4, label='Symulacja')
plt.title('Charakterystyka fazowa')
plt.xlabel('omega [rad/s]')
plt.ylabel('Faza [stopnie]')
plt.legend()
plt.grid(True, which="both")

plt.tight_layout()
plt.show()
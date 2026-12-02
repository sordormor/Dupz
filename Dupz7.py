import numpy as np, sympy as sp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def animate_family(f, avals, xlim, ylim):
    xs = np.linspace(*xlim, 600)
    fig, ax = plt.subplots(); ax.set_xlim(xlim); ax.set_ylim(ylim); ax.grid()
    line, = ax.plot(xs, f(xs, avals[0]))
    def upd(i):
        line.set_ydata(f(xs, avals[i])); ax.set_title(f"a = {avals[i]:.2f}")
    return FuncAnimation(fig, upd, frames=len(avals), interval=50)

A = np.linspace(-3, 3, 100); A2 = np.linspace(0, 2*np.pi, 100)
anim_a = animate_family(lambda x, a: x**2 + a,            A,  (-3, 3), (-3, 3))
anim_b = animate_family(lambda x, a: (x-2)**2 + 0*a,      A,  (-3, 3), (-3, 3))
anim_c = animate_family(lambda x, a: np.cos(x - a),       A2, (-2*np.pi, 2*np.pi), (-1, 1))
anim_d = animate_family(lambda x, a: np.sin(a)*np.cos(x), A2, (-2*np.pi, 2*np.pi), (-1, 1))


Xs = np.linspace(0.01, 2*np.pi, 80)
fig5, ax5 = plt.subplots(); ax5.set_xlim(0, 2*np.pi); ax5.set_ylim(-1, 1)
ln5, = ax5.plot([], [])
def upd5(i):
    x = np.linspace(0, Xs[i], 300); ln5.set_data(x, np.sin(x))
anim5 = FuncAnimation(fig5, upd5, frames=len(Xs), interval=50)

fig6, ax6 = plt.subplots(); ax6.set_xlim(0, 2*np.pi); ax6.set_ylim(-1, 1)
coefs = np.arange(-1, 1.0001, 0.1)
lns6 = [ax6.plot([], [])[0] for _ in coefs]
def upd6(i):
    x = np.linspace(0, Xs[i], 300)
    for c, l in zip(coefs, lns6): l.set_data(x, c*np.sin(x))
anim6 = FuncAnimation(fig6, upd6, frames=len(Xs), interval=50)


t = np.linspace(0, 2*np.pi, 400)
plt.figure(); plt.plot(np.cos(t), np.sin(t)); plt.axis("equal")
plt.figure()
for r in np.arange(0, 2.0001, 0.1): plt.plot(r*np.cos(t), r*np.sin(t))
plt.axis("equal")


t = np.linspace(0, 20*np.pi, 4000)
plt.figure(figsize=(6, 6)); plt.plot(t*np.cos(t), t*np.sin(t)); plt.axis("equal")


fig10, ax10 = plt.subplots(figsize=(6, 6)); R = 20*np.pi
ax10.set_xlim(-R, R); ax10.set_ylim(-R, R); ax10.set_aspect("equal")
ln10, = ax10.plot([], []); aa = np.linspace(0, 2*np.pi, 60)
def upd10(i): ln10.set_data(t*np.cos(t - aa[i]), t*np.sin(t - aa[i]))
anim10 = FuncAnimation(fig10, upd10, frames=len(aa), interval=50)


T, a = sp.symbols("t a", real=True)
g, v0 = sp.Rational(98, 10), 10
v, x, y = sp.Function("v"), sp.Function("x"), sp.Function("y")

vx = sp.dsolve(v(T).diff(T),          v(T), ics={v(0): v0*sp.cos(a)}).rhs
X  = sp.dsolve(x(T).diff(T) - vx,     x(T), ics={x(0): 0}).rhs
vy = sp.dsolve(v(T).diff(T) + g,      v(T), ics={v(0): v0*sp.sin(a)}).rhs
Y  = sp.dsolve(y(T).diff(T) - vy,     y(T), ics={y(0): 0}).rhs
print("x(t) =", X); print("y(t) =", sp.expand(Y))   

X0, Y0 = X.subs(a, sp.pi/4), Y.subs(a, sp.pi/4)         
fX0, fY0 = sp.lambdify(T, X0, "numpy"), sp.lambdify(T, Y0, "numpy")
fX,  fY  = sp.lambdify((T, a), X, "numpy"), sp.lambdify((T, a), Y, "numpy")

def setup(ax, xl=(0, 12), yl=(0, 6)): ax.set_xlim(xl); ax.set_ylim(yl); ax.grid()


tt = np.linspace(0, 3, 300)
fig, ax = plt.subplots(); setup(ax); ax.plot(fX0(tt), fY0(tt))


Ts = np.linspace(0.001, 2.5, 80)
fig18, ax18 = plt.subplots(); setup(ax18); ln18, = ax18.plot([], [])
def upd18(i):
    s = np.linspace(0, Ts[i], 200); ln18.set_data(fX0(s), fY0(s))
anim18 = FuncAnimation(fig18, upd18, frames=len(Ts), interval=50)


angles = np.arange(0, 1.5001, 0.1)
fig, ax = plt.subplots(); setup(ax)
for ang in angles: ax.plot(fX(tt, ang), fY(tt, ang))


fig20, ax20 = plt.subplots(); setup(ax20)
lns20 = [ax20.plot([], [])[0] for _ in angles]
def upd20(i):
    s = np.linspace(0, Ts[i], 200)
    for ang, l in zip(angles, lns20): l.set_data(fX(s, ang), fY(s, ang))
anim20 = FuncAnimation(fig20, upd20, frames=len(Ts), interval=50)


vx2 = sp.dsolve(v(T).diff(T) + v(T),     v(T), ics={v(0): v0*sp.cos(a)}).rhs
X2  = sp.dsolve(x(T).diff(T) - vx2,      x(T), ics={x(0): 0}).rhs
vy2 = sp.dsolve(v(T).diff(T) + g + v(T), v(T), ics={v(0): v0*sp.sin(a)}).rhs
Y2  = sp.dsolve(y(T).diff(T) - vy2,      y(T), ics={y(0): 0}).rhs


fX2, fY2 = sp.lambdify((T, a), X2, "numpy"), sp.lambdify((T, a), Y2, "numpy")
fX20 = sp.lambdify(T, X2.subs(a, sp.pi/4), "numpy")
fY20 = sp.lambdify(T, Y2.subs(a, sp.pi/4), "numpy")

fig, ax = plt.subplots(); setup(ax, (0, 8), (0, 4))
for ang in angles: ax.plot(fX2(tt, ang), fY2(tt, ang))        

fig21, ax21 = plt.subplots(); setup(ax21, (0, 8), (0, 4))
lns21 = [ax21.plot([], [])[0] for _ in angles]
def upd21(i):
    s = np.linspace(0, Ts[i], 200)
    for ang, l in zip(angles, lns21): l.set_data(fX2(s, ang), fY2(s, ang))
anim21 = FuncAnimation(fig21, upd21, frames=len(Ts), interval=50)


fig, ax = plt.subplots(); setup(ax)
ax.plot(fX0(tt),  fY0(tt),  label="без сопротивления")
ax.plot(fX20(tt), fY20(tt), label="с сопротивлением")
ax.legend()

plt.show()

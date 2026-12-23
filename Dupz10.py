import sympy as sp
from sympy import Function, dsolve, Eq, symbols, exp, sin, cos, simplify
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

x = symbols('x')
y = Function('y')

ode1 = Eq(y(x).diff(x, 2) + 4*y(x).diff(x) + 3*y(x), 0)
ics1 = {y(0): 4, y(x).diff(x).subs(x, 0): -2}

fsr = dsolve(ode1, y(x))
print("ФСР / общее решение:", fsr)

basis_funcs = [sp.exp(-x), sp.exp(-3*x)]

print(dsolve(ode1))

sol1 = dsolve(ode1, y(x), ics=ics1)
print("Решение НЗ:", sol1)
y_sol = sol1.rhs    

f_sol = sp.lambdify(x, y_sol, 'numpy')
f_basis1 = sp.lambdify(x, basis_funcs[0], 'numpy')
f_basis2 = sp.lambdify(x, basis_funcs[1], 'numpy')

xx = np.linspace(-5, 5, 500)

plt.figure(figsize=(10, 6))
plt.plot(xx, f_basis1(xx), label='$e^{-x}$')
plt.plot(xx, f_basis2(xx), label='$e^{-3x}$')
plt.plot(xx, f_sol(xx), 'r', linewidth=3, label='Решение НЗ')
plt.ylim(-5, 5)
plt.grid(True)
plt.legend()
plt.title('ФСР и решение начальной задачи')
plt.show()
fig, ax = plt.subplots(figsize=(8, 5))
line, = ax.plot([], [], 'b', lw=2)
trace_lines = []        

ax.set_xlim(-5, 5)
ax.set_ylim(-5, 5)
ax.grid(True)
ax.set_title('Анимация: y(0)=a, y\'(0)=0')

def animate_a(frame):
    a = -4 + 8 * frame / 99         
    ics_a = {y(0): a, y(x).diff(x).subs(x, 0): 0}
    sol_a = dsolve(ode1, y(x), ics=ics_a).rhs
    f_a = sp.lambdify(x, sol_a, 'numpy')
    
    yy = f_a(xx)
    line.set_data(xx, yy)
    
    if frame % 5 == 0:               
        tr, = ax.plot(xx, yy, color='gray', alpha=0.3, lw=1)
        trace_lines.append(tr)
    
    return [line] + trace_lines

ani = FuncAnimation(fig, animate_a, frames=100, interval=50, blit=False)
plt.show()

fig2, ax2 = plt.subplots(figsize=(8, 5))
line2, = ax2.plot([], [], 'r', lw=2)
ax2.set_xlim(-5, 5)
ax2.set_ylim(-20, 20)
ax2.grid(True)
ax2.set_title('Анимация: y(0)=0, y\'(0)=b')

def animate_b(frame):
    b = -15 + 30 * frame / 99
    ics_b = {y(0): 0, y(x).diff(x).subs(x, 0): b}
    sol_b = dsolve(ode1, y(x), ics=ics_b).rhs
    f_b = sp.lambdify(x, sol_b, 'numpy')
    
    line2.set_data(xx, f_b(xx))
    return line2,

ani2 = FuncAnimation(fig2, animate_b, frames=100, interval=50, blit=True)
plt.show()
def solve_and_plot(ode, ics, title=""):
    sol = dsolve(ode, y(x), ics=ics)
    print(title)
    print("Решение:", sol)
    
    f = sp.lambdify(x, sol.rhs, 'numpy')
    xx = np.linspace(-5, 5, 400)
    plt.plot(xx, f(xx), lw=2)
    plt.grid(True)
    plt.title(title)
    plt.show()
    return sol

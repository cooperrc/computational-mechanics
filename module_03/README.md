# Computational Mechanics 03- Initial Value Problems
## Learning to frame engineering equations as numerical methods

Welcome to Computational Mechanics Module #3! In this module we will explore
some more data analysis, find better ways to solve differential equations, and
learn how to solve engineering problems with Python. 

## [01_Catch_Motion](./01_Catch_Motion.md)

* Make use of images and videos for data using `imageio`.
* Create interactive figures using the `%matplotlib notebook` command.
* Utilize mouse clicks with Matplotlib's `mpl_connect()`.
* Prove acceleration of falling bodies is $9.8\rm{m/s}^2$.
* Utilize a numpy .npz file to save and load work __Check the Problems for loading it back into your session__
* Compute numerical derivatives using differences via array slicing.

## [02_Step_Future](./02_Step_Future.md)

* Construct numerical integration of an equation of motion.
* Solve initial-value problems numerically
* Demonstrate Euler's method.
* Criticize Euler's method for numerical integration.

## [03_Get_Oscillations](./03_Get_Oscillations.md)

* Create a vector form of the spring-mass differential equation
* Criticize Euler's method for numerical integration of oscillating
  systems
* Compare Euler-Cromer, Runge-Kutta, Implicit Heun and Euler methods method fixes the amplitude growth (while still being first
* order)
* Demonstrate 1st and 2nd order convergence of integration methods
* Distinguish explicit and implicit integration methods
* Describe differences in stable and unstable methods

## [04_Getting_to_the_root](./04_Getting_to_the_root.md)

* Construct an engineering problem as a root-finding problem
* Use root-finding to find the 0 of a function
* Compare/Contrast bracketing and an open methods for finding roots
* Compare Two bracketing methods: incremental search and bisection methods
* Compare Two open methods: Newton-Raphson and modified secant methods
* Calculate and compare relative error
* Solve an initial value problem with missing initial conditions (the shooting method)

## [HW_03](./HW_03.md)

## [Project_03 - Engineering Design of rocket flights](../projects/03_IVP-project.md)

You are going to end this module with a __bang__ by looking at the
flight path of a firework. Shown above is the initial condition of a
firework, the _Freedom Flyer_ in (a), its final height where it
detonates in (b), the applied forces in the __Free Body Diagram (FBD)__
in (c), and the __momentum__ of the firework $m\mathbf{v}$ and the
propellent $dm \mathbf{u}$ in (d). 

The resulting equation of motion is that the acceleration is
proportional to the speed of the propellent and the mass rate change
$\frac{dm}{dt}$ as such

$$\begin{equation}
m\frac{dv}{dt} = u\frac{dm}{dt} -mg - cv^2.~~~~~~~~(1)
\end{equation}$$

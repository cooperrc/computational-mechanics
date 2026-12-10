# Computational Mechanics 01 - Getting Started
## Working with Python and Numerical Methods

Welcome to Computational Mechanics Module #1 - Getting Started!

There are three modules and one final project. The modules will get us started on our exploration of computational
mechanics using Python, listed below each module are the learning objectives. 

## [01_Interacting_with_Python](./01_Interacting_with_Python.md)
  * Demonstrate the `print()` function. 
  * Define the concept of _function_.
  * Show Python as a calculator.
  * Categorize variables, types, and assignments.
  * Indentify special variables: `True`, `False`, `None`.
  * Demonstrate logical operations 
  * Interpret error messages

## [02_Working_with_Python](./02_Working_with_Python.md)
  * Demonstrate good coding habits and file naming
  * Define a function and identify outputs with `return` 
  * Identify and import libraries for solutions
  * Build multidimensional arrays using NumPy
  * Demonstrate indexing and slicing with NumPy arrays
  * Compare method times with `%%time` magic
  * Demonstrate basic plotting with `pyplot`.

## [03_Numerical_error](./03_Numerical_error.md)
  * Explain numerical integration with the Euler approximation
  * Determine the source of truncation errors
  * Determine the source of roundoff errors
  * Compare numerical solution errors
  * Define absolute error and relative error
  * Evaluate numerical solution convergence

## [HW_01](./HW_01.md)

## [Computational Mechanics Project #01 - Heat Transfer in Forensic Science](../projects/01_Getting-started-project.md)

We can use our current skillset for a macabre application. We can predict the
time of death based upon the current temperature and change in temperature of a
corpse. 

Forensic scientists use Newton's law of cooling to determine the time elapsed
since the loss of life, 

$\frac{dT}{dt} = -K(T-T_a)$,


# Computational Mechanics 02 - Analyze Data
## Learning some statistics and data processing skills in Python

Welcome to Computational Mechanics Module #2 - Analyze Data

There are four modules and one final project. The modules will get us started on our exploration of computational
mechanics using Python, listed below each module are the learning objectives. 


## [01_Cheers_Stats_Beers](./01_Cheers_Stats_Beers.md)
  * Demonstrate importing data from a `csv` file using `pandas`.
  * Define concepts of Data Frame and Series in `pandas`.
  * Demonstrate data cleaning: remove null (NaN) values from a Series.
  * Convert a `panda`s Series into a `numpy` array.
  * Compute maximum and minimum, and range.
  * Compute mean value.
  * Compute the variance and standard deviation.
  * Describe data distributions using mean and standard deviation 
  * Build frequency distribution diagrams (histograms).
  * Describe normal distribution and 3-sigma rule.

## [02_Seeing_Stats](./02_Seeing_Stats.md)
  * Describe importance of plotting your data.
  * Compare and contrast quantitative and categorical data.
  * Build histograms directly on columns of dataframes, using `pandas`.
  * Compute variance and standard deviation using NumPy built-in functions.
  * Explain median and compute it NumPy.
  * Construct and explain box plots using `pyplot`.
  * Describe categorical data supported with bar plots.
  * Interpret multiple data sources with scatter plots and bubble charts.

## [03_Linear_Regression_with_Real_Data](./03_Linear_Regression_with_Real_Data.md)
  * Demonstrate well-designed plots 
  * Demonstrate function definitions and calls
  * Demonstrate linear regression on measured data
  * Evaluate NumPy built-in functions for linear regression

## [04_Stats_and_Montecarlo](./04_Stats_and_Montecarlo.md)
  * Demonstrate "random" number generation in Python$^+$
  * Define a Monte Carlo model
  * Calculate $\pi$ with Monte Carlo
  * Build a model of Brownian motion with Monte Carlo
  * Demonstrate uncertainty propagation with Monte Carlo

  $^+$ Remember, the computer only generates pseudo-random numbers. For
  further information **and** truly random numbers  check
  [www.random.org](https://www.random.org/randomness/) 
  
## [HW_02](./HW_02.md)

## [Project #02 - NYSE random walk predictor](../projects/02_Analyze-data_project.md)

In the [Stats and Monte Carlo](../module_02/04_Stats_and_Montecarlo) module, you created a Brownian motion model to predict the motion of particles in a fluid. The Monte Carlo model took steps in the x- and y-directions with random magnitudes. 

This [random walk](https://en.wikipedia.org/wiki/Random_walk_hypothesis) can be used to predict stock prices. Let's take a look at some data from the New York Stock Exchange [NYSE](https://www.kaggle.com/dgawlik/nyse) from 2010 through 2017. 

> __Important Note__: 
> I am not a financial advisor and these models are _purely_ for academic exercises. If you decide to use anything in these notebooks to make financial decisions, it is _at your own risk_. _I am not an economist/financial advisor/etc., I am just a Professor who likes to learn and exeriment._

Here, I will show an example workflow to analyze and predict the Google
stock price [[GOOGL]](https://en.wikipedia.org/wiki/Alphabet_Inc.) from
2010 - 2014. Then, you can choose your own stock price to evaluate and
create a predictive model. 

1. Explore data and select data of interest
2. Find statistical description of data: mean and standard deviation
3. Create random variables
4. Generate random walk for [[GOOGL]](https://en.wikipedia.org/wiki/Alphabet_Inc.) stock opening price

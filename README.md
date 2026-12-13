# Nigerian Retail Price Forecaster (Pure NumPy Neural Network)

A deep learning regression model built **100% from scratch using only NumPy** (no PyTorch or TensorFlow) to forecast Nigerian retail shelf prices—specifically a **50kg bag of rice**—based on macroeconomic and supply-chain drivers.

## Model Architecture & Math From Scratch
* **Network Structure:** 2-Layer Feedforward Neural Network (`3 Inputs -> 8 Hidden Neurons -> 1 Continuous Price Output`).
* **Activation & Loss:** Implemented **ReLU** activation (`np.maximum`), **Mean Squared Error (MSE)** loss tracking, and manual **backpropagation** with gradient descent (`@` matrix multiplication).
* **Feature Scaling:** Applied Min-Max normalization to align exchange rates, diesel haulage costs, and seasonal flags before training across 3,000 epochs.

## Key Results
* **Convergence:** Training loss dropped smoothly across 3,000 epochs, confirming proper gradient descent convergence.
* **Live Forecast Test:** Given an FX rate of **₦1,650/$**, diesel haulage at **₦1,350/L**, and peak festive demand, the neural network predicted a shelf price of **₦88,189.49**—closely matching real market pricing dynamics.

## Tech Stack
* **NumPy:** Neural network forward pass, backpropagation, weight updates, and synthetic market simulation.
* **Pandas:** Data structuring and feature extraction.
* **Matplotlib:** Training loss curve and Actual vs. Predicted Naira scatter plot.

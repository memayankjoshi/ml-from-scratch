# Micrograd

A small autograd engine, following Andrej Karpathy's [micrograd lecture](https://www.youtube.com/watch?v=VMj-3S1tku0).

A `Value` holds a number and remembers the operations that produced it. Calling `backward()` walks that graph in reverse and fills in the gradients, which is backpropagation. A small multi-layer perceptron is built on top of it.

## What's inside

- `Micrograd.ipynb`: the `Value` class with its operations and backward pass, plus the `Neuron`, `Layer` and `MLP` classes.
- `Micrograd_example.ipynb`: example use of `Value` and the MLP.

## Run it

Open the notebooks in Jupyter. No extra packages are needed beyond Python.

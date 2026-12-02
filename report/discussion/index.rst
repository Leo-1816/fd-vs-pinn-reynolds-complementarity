.. _sec-discussion:

Discussion: is the PINN worth it?
=================================

The result in one picture
-------------------------

On the starved case, the finite differences give the solution in a fraction
of a second. The PINN needs minutes of training, and its result is less
accurate (:ref:`sec-pinn-starved`). The figure below, measured on the
computer that builds this report, shows where this time goes.

.. plot:: ../figures/fd_vs_pinn_timing.py

Where the time goes
-------------------

**One epoch is cheap, but we need tens of thousands of them.** An epoch is one
small step of gradient descent. Each step only improves the network a little,
and the loss landscape is full of cheap wrong valleys (oil leaking, no
pressure). So training needs many steps. The finite differences, on the other
hand, need only a few Newton steps on each grid level, and each one solves
the discrete equations exactly.

**Inside an epoch, the backward pass costs the most** (right part of the
figure). The loss already contains second derivatives of the network. To get
the gradient with respect to the weights, PyTorch must go back through this
whole "derivative of a derivative" graph.

**The network is too small to use the computer well.** Most of the time goes
into launching many small operations, not into the arithmetic itself. This is
why using more collocation points, single precision or a graphics card (GPU)
changes very little at this size.

How sure are we?
----------------

We tested one kind of network, one optimiser (Adam) and hand-picked weights.
Other choices could make the PINN faster: a second-order optimiser such as
L-BFGS, compiling the code to cut the overhead, or an equation that fixes the
flow rate so oil cannot leak. Each could save a factor of a few, maybe ten.
Even together, they would not bring the training down to the time of one
finite-difference solve, and the PINN would very likely stay less accurate.

**The comparison is not even.** The finite-difference solver is a tool made
for this one problem: it uses what we know about it (the combined unknown,
Newton's method). A PINN is a general method that only sees the equations
through its loss. We cannot expect it to beat a tool designed for exactly this
case. The computer also helps the finite differences. They run on the
processor (CPU), and the processor of this computer (Apple M3) is fast for
this kind of work. PINNs are usually trained on a graphics card (GPU). This
computer has no separate graphics card, only a small GPU inside the chip, and
PyTorch cannot use it in double precision (float64), which we use. For our
small network a GPU would not change much (see above), but on bigger problems
this matters.

This agrees with the literature. :cite:t:`grossmann2023pinnfem` compared PINNs
and the finite element method on several equations and found that the PINNs
did not beat it, neither in solution time nor in accuracy.
:cite:t:`mcgreivy2024weak` warn that many papers claiming that machine learning
beats classical solvers compare against weak classical methods.

A second learning rate
----------------------

With one fixed learning rate, the loss of the starved case keeps jumping up
during training (:ref:`sec-pinn-starved`). We test a smaller learning rate for
the last epochs (values in the figure titles). The training is the same as
before until the change.

.. plot:: ../figures/starved_pinn_multiple_lr_loss_vs_epochs.py

.. plot:: ../figures/starved_pinn_multiple_lr_error_vs_epochs.py

After the change, the loss no longer jumps and stays almost flat. The errors
also stop jumping, but they do not get much smaller: the error on
:math:`\theta` goes down slowly, the errors on :math:`P` and :math:`W` go up a
little. The final error on :math:`W` is of the same size as with one learning
rate.

What about 2D or a time-dependent problem?
------------------------------------------

- **2D (elliptical contact).** The finite-difference method of the HDR is
  written for 2D and only needs sparse matrices. The PINN would need many more
  collocation points, and the jump of :math:`\theta` would run along a whole
  curve. We expect the finite differences to stay far ahead.
- **Time-dependent problem.** The finite differences march in time, and each
  time step starts from the previous one, so it is cheap. A PINN would learn
  the whole history at once, with time as an extra input. This is a known weak
  point of PINNs: they can fit late times before early ones
  :cite:p:`wang2022causality`, and they struggle with things that are carried
  along, like our oil and its moving meniscus.

For these reasons, we do not extend the comparison to 2D or to a
time-dependent problem. Instead, we look for uses of the PINN where the finite
differences are less comfortable.

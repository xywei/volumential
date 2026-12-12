.. _helmholtz-split:

Windowed RKE Tables for Helmholtz and Yukawa
============================================

Parameterized near-field tables for 2D and 3D Helmholtz, Yukawa, and complex
damped kernels are assembled directly through
:func:`volumential.rke_table_assembly.assemble_windowed_parameterized_table`
and :func:`volumential.rke_table_assembly.assemble_windowed_damped_table`.

The legacy online ``helmholtz_split`` correction path on
:class:`~volumential.wranglers.sumpy_backend.FPNDSumpyExpansionWrangler` has
been retired in favor of preassembled windowed RKE tables, which work
identically with both the :mod:`sumpy` and :mod:`pyfmmlib` backends and
eliminate online P2P split overhead.

Usage
-----

.. code-block:: python

   from volumential.rke_table_assembly import assemble_windowed_parameterized_table

   table, cert = assemble_windowed_parameterized_table(
       "helmholtz_cache.sqlite",
       dim=3,
       kernel_type="Helmholtz",
       q_order=4,
       parameter=6.0,
       source_box_level=2,
       root_extent=1.0,
   )

The channel family is computed once on the unit reference box using separable
1D heat-kernel quadrature (:mod:`volumential.windowed_entry`) and reused across
every tree level and parameter value inside the window coverage
:math:`|k| b \le \Theta`.

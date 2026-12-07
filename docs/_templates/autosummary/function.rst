{%- if fullname == "optimalportfolios.cvx_maximize_portfolio_sharpe" -%}
.. _optimalportfolios-cvx-maximize-portfolio-sharpe:

{{ ("Maximum-Sharpe portfolio optimization in Python with " ~ objname) | escape | underline }}

.. meta::
   :description: Calculate maximum-Sharpe portfolio weights from expected returns, a covariance matrix and portfolio constraints. See the Python function and a worked example.

For an example with fixed net exposure and an exposure band, see
:doc:`the maximum-Sharpe methodology and worked example </mean_variance_objectives>`.

.. currentmodule:: {{ module }}

.. autofunction:: {{ objname }}
{%- else -%}
{% include "autosummary/base.rst" %}
{%- endif -%}

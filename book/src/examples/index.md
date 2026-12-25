# Examples Gallery

Runnable examples in [`krabilorean/examples/`](https://github.com/kaidokert/krabilorean-rs/tree/main/krabilorean/examples).

<div class="example-grid">
  <a class="example-card" href="adc-voltage.html">
    <span class="card-tag">Fixed-Point · Online</span>
    <span class="card-title">Calibrated ADC Voltage</span>
    <span class="card-desc">Feed <code>U8F24</code> volts directly into extrema, undervoltage crossings, 0.1 V histogram bands, and reference standard deviation.</span>
  </a>
  <a class="example-card" href="caller-capture.html">
    <span class="card-tag">Capture</span>
    <span class="card-title">Hardware-Trip Capture Banks</span>
    <span class="card-desc">Freeze 8 pre-trigger + 8 post-trigger commutation intervals around an external protection trip.</span>
  </a>
  <a class="example-card" href="static-escalation.html">
    <span class="card-tag">Static · Const Init</span>
    <span class="card-title">Static Multi-Signal Escalation</span>
    <span class="card-desc"><code>const</code>-initialize three directional transient detectors, capture engines, and a shared windowed workspace inside a <code>static</code>.</span>
  </a>
  <a class="example-card" href="time-gates.html">
    <span class="card-tag">Capture · TimeGate</span>
    <span class="card-title">Time-Gated Cooldowns &amp; Budgets</span>
    <span class="card-desc">Combine sample-count warm-up with caller-timestamped capture cooldowns, publish budgets, and retry throttling across sample rates.</span>
  </a>
</div>

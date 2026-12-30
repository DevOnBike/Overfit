// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using System.Collections.Concurrent;
using System.Globalization;
using System.Threading.Channels;
using DevOnBike.Overfit.Anomalies.Alerting.Abstractions;
using DevOnBike.Overfit.Anomalies.Contracts;
using DevOnBike.Overfit.Runtime;

namespace DevOnBike.Overfit.Anomalies.Alerting
{
    /// <summary>
    ///     Evaluates anomaly scores against configured thresholds and dispatches
    ///     alert events to registered <see cref="IAlertSink" /> implementations.
    ///     Hot-path contract:
    ///     <see cref="TryAlert" /> is synchronous and non-blocking.
    ///     Sink calls are dispatched via an internal <see cref="Channel{T}" /> and
    ///     executed by a background consumer task — the scoring loop is never delayed
    ///     by slow sinks, network timeouts, or sink failures.
    ///     Cooldown:
    ///     Alerts for the same pod are suppressed until <see cref="AlertEngineConfig.CooldownDuration" />
    ///     has elapsed since the last fired alert. This prevents alert storms
    ///     during sustained anomaly periods.
    ///     Usage:
    ///     <code>
    ///   await using var engine = new AlertEngine(config, teamsWebhookSink, pagerDutySink);
    ///   // ...in scoring loop:
    ///   var score = scorer.Score(features, reconstruction);
    ///   engine.TryAlert(podName, score, mse);
    /// </code>
    /// </summary>
    public sealed class AlertEngine : IAsyncDisposable
    {
        private readonly IClock _clock;
        private readonly AlertEngineConfig _config;
        private readonly Task _consumer;

        // Per-pod last-alert timestamp stored as UTC ticks for lock-free compare, read from _clock so a
        // replay measures the cooldown against the data's timeline rather than the machine's.
        private readonly ConcurrentDictionary<string, long> _lastAlertTicks = new();

        // Bounded channel isolates the hot-path from slow sinks.
        // DropOldest: if sinks fall behind, recent alerts take priority over old ones.
        private readonly Channel<AlertEvent> _queue;
        private readonly IReadOnlyList<IAlertSink> _sinks;

        // Diagnostics
        private long _alertsFired;
        private long _alertsSuppressed;

        /// <param name="config">Engine configuration. Pass null for defaults.</param>
        /// <param name="sinks">One or more alert sinks. Must not be empty.</param>
        /// <exception cref="ArgumentException">When sinks is empty.</exception>
        public AlertEngine(AlertEngineConfig config, params IAlertSink[] sinks)
            : this(config, SystemClock.Instance, sinks)
        {
        }

        /// <param name="config">Engine configuration. Pass null for defaults.</param>
        /// <param name="clock">
        /// The clock the cooldown and the alert timestamp are measured against.
        ///
        /// <para><b>Injected because the cooldown cannot otherwise be tested at the duration it ships
        /// with.</b> The default is five minutes; the only expiry test this class had reconfigured it to
        /// 30 ms and slept 60 ms, so the shipped value was never exercised and the test raced the box.</para>
        ///
        /// <para><b>And because a replay is not the wall clock.</b> The guard feeds recorded history through
        /// <c>RunCycleAsync(DateTimeOffset)</c> — a day of data in seconds of real time. An engine reading
        /// <c>DateTime.UtcNow</c> would suppress every alert after the first for the whole replay and stamp
        /// each one with the time the replay ran, not the time the incident happened.</para>
        /// </param>
        /// <param name="sinks">One or more alert sinks. Must not be empty.</param>
        public AlertEngine(AlertEngineConfig config, IClock clock, params IAlertSink[] sinks)
        {
            ArgumentNullException.ThrowIfNull(clock);
            ArgumentNullException.ThrowIfNull(sinks);

            _clock = clock;

            if (sinks.Length == 0)
            {
                throw new ArgumentException("At least one alert sink is required.", nameof(sinks));
            }

            _config = config ?? new AlertEngineConfig();
            _sinks = sinks;

            if (_config.AlertThreshold <= 0f || _config.AlertThreshold > 1f)
            {
                throw new ArgumentException(
                    string.Create(
                        CultureInfo.InvariantCulture,
                        $"AlertThreshold must be in (0, 1], got {_config.AlertThreshold}."),
                    nameof(config));
            }

            if (_config.CriticalThreshold < _config.AlertThreshold)
            {
                throw new ArgumentException(
                    string.Create(
                        CultureInfo.InvariantCulture,
                        $"CriticalThreshold ({_config.CriticalThreshold}) must be >= " +
                        $"AlertThreshold ({_config.AlertThreshold})."),
                    nameof(config));
            }

            _queue = Channel.CreateBounded<AlertEvent>(new BoundedChannelOptions(_config.DispatchQueueCapacity)
            {
                FullMode = BoundedChannelFullMode.DropOldest,
                SingleReader = true,
                SingleWriter = false,
                AllowSynchronousContinuations = false
            });

            _consumer = ConsumeAsync();
        }

        /// <summary>Total alerts dispatched to the queue since construction.</summary>
        public long AlertsFired => Volatile.Read(ref _alertsFired);

        /// <summary>Alerts suppressed due to being below threshold or within cooldown.</summary>
        public long AlertsSuppressed => Volatile.Read(ref _alertsSuppressed);

        // -------------------------------------------------------------------------
        // Lifecycle
        // -------------------------------------------------------------------------

        /// <summary>
        ///     Completes the dispatch queue, waits for all pending alerts to be
        ///     delivered, then disposes background resources.
        /// </summary>
        public async ValueTask DisposeAsync()
        {
            // Signal no more alerts will be written, then wait for the consumer
            // to drain all pending events before returning.
            _queue.Writer.TryComplete();
            await _consumer.ConfigureAwait(false);
        }

        // -------------------------------------------------------------------------
        // Hot-path
        // -------------------------------------------------------------------------

        /// <summary>
        ///     Evaluates the anomaly score and enqueues an alert if conditions are met.
        ///     Returns true if an alert was enqueued.
        ///     Returns false if score is below threshold or pod is within cooldown.
        ///     This method is synchronous and non-blocking — safe to call on the
        ///     inference thread at scraping frequency (≥1/10 s).
        /// </summary>
        /// <param name="podName">K8s pod identifier.</param>
        /// <param name="anomalyScore">Score ∈ [0, 1] from <c>ReconstructionScorer</c>.</param>
        /// <param name="reconstructionMse">Raw MSE for diagnostic purposes.</param>
        public bool TryAlert(string podName, float anomalyScore, float reconstructionMse)
        {
            ArgumentException.ThrowIfNullOrEmpty(podName);

            if (anomalyScore < _config.AlertThreshold)
            {
                Interlocked.Increment(ref _alertsSuppressed);
                return false;
            }

            if (IsInCooldown(podName))
            {
                Interlocked.Increment(ref _alertsSuppressed);
                return false;
            }

            var alert = new AlertEvent
            {
                PodName = podName,
                AnomalyScore = anomalyScore,
                ReconstructionMse = reconstructionMse,
                DetectedAt = _clock.UtcNow.UtcDateTime,
                Severity = anomalyScore >= _config.CriticalThreshold ? AlertSeverity.Critical : AlertSeverity.Warning
            };

            // Non-blocking write — TryWrite never waits
            _queue.Writer.TryWrite(alert);

            RecordAlertTime(podName);
            Interlocked.Increment(ref _alertsFired);

            return true;
        }

        // -------------------------------------------------------------------------
        // Background consumer
        // -------------------------------------------------------------------------

        private async Task ConsumeAsync()
        {
            // No cancellation token — drain the queue gracefully until writer is completed.
            // ReadAllAsync() completes naturally when TryComplete() is called and the queue is empty.
            await foreach (var alert in _queue.Reader.ReadAllAsync().ConfigureAwait(false))
            {
                await DispatchToSinksAsync(alert).ConfigureAwait(false);
            }
        }

        private async Task DispatchToSinksAsync(AlertEvent alert)
        {
            foreach (var sink in _sinks)
            {
                try
                {
                    // CancellationToken.None, and said out loud rather than left to a field. This engine
                    // shuts down by DRAINING, not by cancelling: DisposeAsync completes the writer and
                    // awaits the consumer so every queued alert is delivered. Until 2026-12-30 the argument
                    // was a private CancellationTokenSource that was constructed, read here, and disposed -
                    // and NEVER cancelled, by this class or any other. So the dispatch advertised a
                    // cancellation it could not perform, which is the OVERFIT041 failure shape one level up:
                    // a sink author sees a token, writes a cooperative loop around it, and that loop can
                    // never be entered. Removing the field changes no behaviour, which is provable rather
                    // than asserted: a token that is never cancelled and CancellationToken.None differ only
                    // in CanBeCanceled and in whether Register runs, and no IAlertSink implementation here
                    // reads either (checked 2026-12-30: zero hits for CanBeCanceled or .Register( in
                    // Sources/Anomalies).
                    await sink.SendAsync(alert, CancellationToken.None).ConfigureAwait(false);
                }
                catch
                {
                    // Sink failures are silently swallowed — a bad sink must not
                    // prevent delivery to other sinks or block the consumer loop.
                    // Implementors should log inside their IAlertSink.SendAsync.
                }
            }
        }

        // -------------------------------------------------------------------------
        // Cooldown helpers
        // -------------------------------------------------------------------------

        private bool IsInCooldown(string podName)
        {
            if (!_lastAlertTicks.TryGetValue(podName, out var lastTicks))
            {
                return false;
            }

            var elapsed = TimeSpan.FromTicks(_clock.UtcNow.UtcTicks - lastTicks);
            return elapsed < _config.CooldownDuration;
        }

        private void RecordAlertTime(string podName)
        {
            _lastAlertTicks[podName] = _clock.UtcNow.UtcTicks;
        }
    }

}
"""A Leaflet trip player, entirely in the browser, with no extra CDN plugins."""

from branca.element import MacroElement, Template
import pandas as pd


class TripPlayback(MacroElement):
    """Animate a car along timestamped samples; event clicks seek and explain.

    Coordinates/speeds interpolate between samples. Pausing, seeking and speed
    changes never rerun Streamlit. A collision pauses playback at its exact
    timestamp; resuming follows the recorded, stationary post-impact samples.
    """

    _template = Template(r"""
    {% macro script(this, kwargs) %}
    (function () {
        const map = {{ this._parent.get_name() }};
        const samples = {{ this.samples | tojson }};
        const events = {{ this.events | tojson }};
        const markers = [{% for marker in this.markers %}{{ marker.get_name() }},{% endfor %}];
        events.forEach((event, index) => { event.marker = markers[index]; });
        events.sort((a, b) => a.time - b.time);
        // Keep both credits, replacing only Leaflet's default flag-bearing prefix.
        map.attributionControl.setPrefix('<a href="https://leafletjs.com" title="Библиотека карт Leaflet">Leaflet</a>');

        const carSVG = '<svg viewBox="0 0 40 40" width="40" height="40" aria-hidden="true">' +
            '<circle cx="20" cy="20" r="19" fill="white" stroke="#cbd5e1"/>' +
            '<rect x="9" y="10" width="5" height="8" rx="2" fill="#0f172a"/>' +
            '<rect x="26" y="10" width="5" height="8" rx="2" fill="#0f172a"/>' +
            '<rect x="9" y="25" width="5" height="8" rx="2" fill="#0f172a"/>' +
            '<rect x="26" y="25" width="5" height="8" rx="2" fill="#0f172a"/>' +
            '<rect x="12" y="5" width="16" height="31" rx="6" fill="#0284c7" stroke="#075985"/>' +
            '<path d="M14 13 Q20 9 26 13 L25 19 H15Z" fill="#dbeafe"/>' +
            '<rect x="15" y="26" width="10" height="5" rx="1" fill="#dbeafe"/>' +
            '<path d="M14 7 H17 M23 7 H26" stroke="white" stroke-width="2"/>' +
            '<path d="M14 34 H17 M23 34 H26" stroke="#ef4444" stroke-width="2"/></svg>';
        const car = L.marker([samples[0].lat, samples[0].lon], {
            icon: L.divIcon({className: 'trip-car', html: '<div class="trip-car-body">' + carSVG + '</div>',
                             iconSize: [40, 40], iconAnchor: [20, 20]}),
            zIndexOffset: 1500, title: 'Автомобиль'
        }).addTo(map).bindTooltip('Автомобиль', {direction: 'top', offset: [0, -18]});

        const state = {time: 0, playing: false, rate: 30, last: 0, frame: null, heading: 0, destroyed: false};
        const duration = samples[samples.length - 1].time;
        let panel, play, reset, rate, slider, clock, speed, detail;
        const control = L.control({position: 'bottomleft'});
        control.onAdd = function () {
            panel = L.DomUtil.create('div', 'trip-player');
            panel.style.cssText = 'background:white;color:#0f172a;padding:10px;border-radius:10px;' +
                'box-shadow:0 2px 12px #0003;width:min(460px,calc(100vw - 42px));box-sizing:border-box;font:14px/1.4 sans-serif';
            panel.innerHTML = '<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">' +
                '<button type="button" class="trip-play" aria-label="Воспроизвести поездку">▶ Старт</button>' +
                '<button type="button" class="trip-reset" title="В начало" aria-label="В начало">↺</button>' +
                '<select class="trip-rate" aria-label="Скорость воспроизведения">' +
                '<option value="1">1×</option><option value="5">5×</option><option value="10">10×</option>' +
                '<option value="30" selected>30×</option><option value="60">60×</option><option value="120">120×</option></select>' +
                '<span class="trip-clock" style="font-variant-numeric:tabular-nums"></span>' +
                '<strong class="trip-speed"></strong></div>' +
                '<input class="trip-seek" type="range" min="0" step="1" value="0" aria-label="Момент поездки" ' +
                'style="width:100%;margin:10px 0 4px;accent-color:#2563eb">' +
                '<div class="trip-detail" style="font-size:13px;line-height:1.35" aria-live="polite"></div>';
            play = panel.querySelector('.trip-play'); reset = panel.querySelector('.trip-reset');
            rate = panel.querySelector('.trip-rate'); slider = panel.querySelector('.trip-seek');
            clock = panel.querySelector('.trip-clock'); speed = panel.querySelector('.trip-speed');
            detail = panel.querySelector('.trip-detail'); slider.max = duration;
            panel.querySelectorAll('button,select').forEach(element => {
                element.style.cssText = 'font:inherit;min-height:32px;border:1px solid #cbd5e1;border-radius:6px;background:#f8fafc;color:#0f172a;cursor:pointer';
            });
            L.DomEvent.disableClickPropagation(panel);
            L.DomEvent.disableScrollPropagation(panel);
            return panel;
        };
        control.addTo(map);
        // Streamlit tabs render hidden iframes too. Fit only when the map has
        // a real size, and invalidate it on subsequent container resizes.
        let fitted = false;
        function resizeMap() {
            const box = map.getContainer().getBoundingClientRect();
            if (box.width <= 0 || box.height <= 0) return;
            map.invalidateSize({pan: false});
            if (!fitted) {
                fitted = true;
                const bounds = L.latLngBounds(samples.map(sample => [sample.lat, sample.lon]));
                map.fitBounds(bounds, {paddingTopLeft: [24, 24], paddingBottomRight: [24, 160], maxZoom: 16, animate: false});
            }
        }
        const observer = new ResizeObserver(resizeMap);
        observer.observe(map.getContainer());
        window.addEventListener('resize', resizeMap);
        requestAnimationFrame(resizeMap);
        map.on('unload', function () { observer.disconnect(); window.removeEventListener('resize', resizeMap); });
        function position(time) {
            let low = 0, high = samples.length - 1;
            while (low < high) {
                const mid = Math.ceil((low + high) / 2);
                if (samples[mid].time <= time) low = mid; else high = mid - 1;
            }
            return low;
        }
        function setDetail(text) {
            if (detail.textContent !== text) detail.textContent = text;
        }
        function draw() {
            const index = position(state.time), a = samples[index], b = samples[Math.min(index + 1, samples.length - 1)];
            const fraction = b.time > a.time ? (state.time - a.time) / (b.time - a.time) : 0;
            const lat = a.lat + (b.lat - a.lat) * fraction, lon = a.lon + (b.lon - a.lon) * fraction;
            const kmh = a.speed + (b.speed - a.speed) * fraction;
            car.setLatLng([lat, lon]);
            if (Math.abs(b.lat - a.lat) + Math.abs(b.lon - a.lon) > 1e-10) {
                state.heading = Math.atan2((b.lon - a.lon) * Math.cos(lat * Math.PI / 180), b.lat - a.lat) * 180 / Math.PI;
            }
            car.getElement().querySelector('.trip-car-body').style.transform = 'rotate(' + state.heading + 'deg)';
            clock.textContent = a.clock;
            speed.textContent = kmh.toFixed(1).replace('.', ',') + ' км/ч';
            slider.value = Math.floor(state.time);
            slider.setAttribute('aria-valuetext', a.clock + ' · ' + speed.textContent);
            car.setTooltipContent('Автомобиль · ' + a.clock + ' · ' + speed.textContent);
            let current = null;
            for (const event of events) { if (event.time <= state.time) current = event; else break; }
            setDetail(current ? current.name + ': ' + current.description :
                      (state.time === 0 ? 'Начало поездки' : 'К этому моменту событий нет'));
            car.getElement().style.filter = current && current.type === 'CRASH' ? 'drop-shadow(0 0 5px #dc2626)' : '';
            panel.dataset.time = state.time.toFixed(3);
            panel.dataset.playing = String(state.playing);
            panel.dataset.lat = lat.toFixed(7); panel.dataset.lon = lon.toFixed(7);
        }
        function pause() {
            state.playing = false;
            if (state.frame !== null) cancelAnimationFrame(state.frame);
            state.frame = null; play.textContent = '▶ Старт';
            play.setAttribute('aria-label', 'Воспроизвести поездку');
            panel.dataset.playing = 'false';
        }
        function tick(now) {
            if (!state.playing || state.destroyed) return;
            // The first RAF timestamp can precede the click's performance.now()
            // within a frame. Never rewind into the collision when resuming.
            const next = Math.min(duration, state.time + Math.max(0, now - state.last) / 1000 * state.rate);
            const collision = events.find(event => event.type === 'CRASH' && event.time > state.time && event.time <= next);
            state.time = collision ? collision.time : next;
            state.last = now;
            draw();
            if (collision) { pause(); collision.marker.openPopup(); }
            else if (state.time >= duration) pause();
            else state.frame = requestAnimationFrame(tick);
        }
        play.addEventListener('click', function () {
            if (state.playing) { pause(); return; }
            if (state.time >= duration) state.time = 0;
            state.playing = true; state.last = performance.now();
            play.textContent = '⏸ Пауза'; play.setAttribute('aria-label', 'Пауза');
            draw(); state.frame = requestAnimationFrame(tick);
        });
        reset.addEventListener('click', function () { pause(); state.time = 0; map.closePopup(); draw(); });
        rate.addEventListener('change', function () { state.rate = Number(rate.value); state.last = performance.now(); });
        slider.addEventListener('input', function () { pause(); state.time = Number(slider.value); map.closePopup(); draw(); });
        events.forEach(event => event.marker.on('click', function () {
            pause(); state.time = event.time; draw();
            setDetail(event.name + ': ' + event.description);
            event.marker.openPopup();
        }));
        map.on('unload', function () { state.destroyed = true; pause(); });
        draw();
    })();
    {% endmacro %}
    """)

    def __init__(self, telemetry: pd.DataFrame, events: list[dict], markers: list):
        super().__init__()
        self._name = "TripPlayback"
        start = telemetry["timestamp"].iloc[0]
        self.samples = [
            {"time": (row.timestamp - start).total_seconds(), "lat": float(row.lat),
             "lon": float(row.lon), "speed": float(row.speed_kmh), "clock": row.timestamp.strftime("%H:%M:%S")}
            for row in telemetry.itertuples()
        ]
        self.events = events
        self.markers = markers

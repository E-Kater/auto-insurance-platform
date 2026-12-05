/* Pure packet receiver. The archive is owned by the player, never this detector. */
(function (root) {
  class PacketReceiver {
    constructor(limits) {
      this.limits = limits; this.packets = []; this.events = []; this.active = {};
      this.pending = []; this.lost = false; this.stoppedAt = null;
    }
    add(type, packet, text, value) {
      const event = {type, incident_at: packet.timestamp, t: packet.t, lat: packet.lat,
        lon: packet.lon, value, text};
      this.events.push(event); return event;
    }
    receive(packet) {
      const previous = this.packets.at(-1), fresh = [];
      if (previous && packet.t <= previous.t) throw new Error('Пакеты пришли не по порядку');
      if (this.lost) {
        fresh.push(this.add('RESTORED', packet, 'Получен новый пакет. Пропущенные точки не достраиваются.'));
        this.lost = false;
      }
      const gap = previous && packet.t - previous.t > 1.01;
      if (gap) { this.active = {}; this.stoppedAt = null; }
      this.packets.push(packet);
      this.pending = this.pending.filter(hit => packet.t - hit.t <= 2);
      if (packet.accel_z > this.limits.CRASH) this.pending.push(packet);
      // Silence and a bump on a parked car do not establish a moving-to-stopped transition.
      const stop = packet.speed_kmh <= .01 && previous && previous.speed_kmh > .01;
      const moving = this.packets.some(p => packet.t - p.t <= 2 && p.t < packet.t && p.speed_kmh > 1);
      if (stop && moving && this.pending.length) {
        const hit = this.pending.reduce((a, b) => a.accel_z >= b.accel_z ? a : b);
        fresh.push(this.add('CRASH', hit, `Удар ${hit.accel_z.toFixed(1)} g, затем остановка в пределах 2 секунд.`, hit.accel_z));
        this.pending = [];
      }
      const hour = Number(packet.timestamp.slice(11, 13));
      const conditions = {
        SPEEDING: [packet.speed_kmh > this.limits.SPEEDING, this.limits.speeding_duration, `Скорость ${packet.speed_kmh.toFixed(0)} км/ч выше порога ${this.limits.SPEEDING}.`, packet.speed_kmh],
        HARD_BRAKING: [packet.accel_x < this.limits.HARD_BRAKING, 0, `Продольное замедление ${packet.accel_x.toFixed(2)} g.`, packet.accel_x],
        HARD_ACCEL: [packet.accel_x > this.limits.HARD_ACCEL, 0, `Продольное ускорение ${packet.accel_x.toFixed(2)} g.`, packet.accel_x],
        SHARP_TURN: [Math.abs(packet.gyro_z) > this.limits.SHARP_TURN, 0, `Поворот: угловая скорость ${packet.gyro_z.toFixed(2)} рад/с.`, packet.gyro_z],
        NIGHT_DRIVING: [hour >= 23 || hour < 6, 0, 'Получен пакет в ночном окне 23:00–06:00 МСК.', null]
      };
      for (const [type, [matches, duration, text, value]] of Object.entries(conditions)) {
        if (!matches) { delete this.active[type]; continue; }
        const state = this.active[type] ||= {count: 0, sent: false}; state.count++;
        if (!state.sent && state.count >= Math.max(1, duration)) {
          fresh.push(this.add(type, packet, text, value)); state.sent = true;
        }
      }
      if (packet.speed_kmh <= .01) {
        this.stoppedAt ??= packet.t;
        if (!this.active.STOPPED && packet.t - this.stoppedAt >= this.limits.long_stop_after) {
          fresh.push(this.add('STOPPED', packet, 'Остановка от 2 минут при работающей связи. Сама по себе не означает ДТП.'));
          this.active.STOPPED = true;
        }
      } else { this.stoppedAt = null; delete this.active.STOPPED; }
      return fresh;
    }
    tick(cursor) {
      const last = this.packets.at(-1);
      if (!last || this.lost || cursor - last.t < this.limits.lost_after) return [];
      this.lost = true;
      const at = new Date(last.timestamp.replace(' ', 'T') + 'Z'); at.setUTCSeconds(at.getUTCSeconds() + this.limits.lost_after);
      return [this.add('NO_SIGNAL', {...last, t: last.t + this.limits.lost_after,
        timestamp: at.toISOString().slice(0, 19).replace('T', ' ')},
      'Нет пакетов 15 секунд. Скорость и координаты устарели; ДТП не подтверждено.')];
    }
  }
  root.PacketReceiver = PacketReceiver;
  if (typeof module !== 'undefined') module.exports = {PacketReceiver};
})(globalThis);

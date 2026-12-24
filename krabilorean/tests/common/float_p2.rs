//! A separately structured floating-point P² recurrence, shared by the numerical tests.

pub struct FloatP2 {
    p: f64,
    /// `q / d`, kept exact so the adjustment test isn't decided by accumulated float error.
    numerator: u64,
    denominator: u64,
    samples: usize,
    warmup: Vec<f64>,
    heights: [f64; 5],
    positions: [f64; 5],
}

impl FloatP2 {
    pub fn new(numerator: u32, denominator: u32) -> Self {
        Self {
            p: f64::from(numerator) / f64::from(denominator),
            numerator: u64::from(numerator),
            denominator: u64::from(denominator),
            samples: 0,
            warmup: Vec::new(),
            heights: [0.0; 5],
            positions: [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    }

    /// `desired_i - position` compared with one whole position, from the closed form
    /// `1 + (n - 1) * f_i` over the common denominator `2 * d`.
    fn due(&self, i: usize) -> f64 {
        let (q, d) = (self.numerator as i128, self.denominator as i128);
        let fraction = [0, q, 2 * q, d + q, 2 * d][i];
        let desired = 2 * d + (self.samples as i128 - 1) * fraction;
        let difference = desired - self.positions[i] as i128 * 2 * d;
        if difference >= 2 * d {
            1.0
        } else if difference <= -2 * d {
            -1.0
        } else {
            0.0
        }
    }

    pub fn update(&mut self, x: f64) {
        self.samples += 1;
        if self.warmup.len() < 5 {
            self.warmup.push(x);
            self.warmup.sort_by(f64::total_cmp);
            for (target, value) in self.heights.iter_mut().zip(self.warmup.iter()) {
                *target = *value;
            }
            return;
        }
        let k = if x < self.heights[0] {
            self.heights[0] = x;
            0
        } else if x >= self.heights[4] {
            self.heights[4] = x;
            3
        } else {
            (0..4)
                .find(|&index| x < self.heights[index + 1])
                .expect("interval")
        };
        for position in &mut self.positions[k + 1..] {
            *position += 1.0;
        }
        for i in 1..4 {
            let due = self.due(i);
            let direction = if due > 0.0 && self.positions[i + 1] - self.positions[i] > 1.0 {
                1.0
            } else if due < 0.0 && self.positions[i - 1] - self.positions[i] < -1.0 {
                -1.0
            } else {
                continue;
            };
            let n = self.positions;
            let q = self.heights;
            let candidate = q[i]
                + direction / (n[i + 1] - n[i - 1])
                    * ((n[i] - n[i - 1] + direction) * (q[i + 1] - q[i]) / (n[i + 1] - n[i])
                        + (n[i + 1] - n[i] - direction) * (q[i] - q[i - 1]) / (n[i] - n[i - 1]));
            self.heights[i] = if q[i - 1] < candidate && candidate < q[i + 1] {
                candidate
            } else {
                let adjacent = if direction > 0.0 { i + 1 } else { i - 1 };
                q[i] + direction * (q[adjacent] - q[i]) / (n[adjacent] - n[i])
            };
            self.positions[i] += direction;
        }
    }
    pub fn estimate(&self) -> f64 {
        if self.samples <= 5 {
            let rank = (self.p * (self.warmup.len() - 1) as f64).floor() as usize;
            self.warmup[rank]
        } else {
            self.heights[2]
        }
    }
}

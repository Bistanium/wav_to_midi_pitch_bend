use super::math::linspace_int;

pub struct Regions {
    borders: Vec<usize>,
    regions: Vec<[usize; 2]>,
    peaks: Vec<usize>,
    none_region: Vec<[usize; 2]>,
    none_peak: Vec<usize>,
    n_array: Vec<usize>,
    win_size: usize,
}

impl Regions {
    pub fn new(win_size: usize, n_min: f64, n_max: f64) -> Self {
        let n_array = linspace_int(n_min, n_max, win_size);
        Self {
            borders: vec![0; win_size + 1],
            regions: Vec::with_capacity(win_size),
            peaks: Vec::with_capacity(win_size),
            none_region: vec![[0, 0]],
            none_peak: vec![0],
            n_array,
            win_size,
        }
    }

    fn detect_peaks(&mut self, data: &[f64]) {
        self.peaks.clear();
        for i in 0..self.win_size {
            let n = self.n_array[i];

            if i < n || i + n + 1 > self.win_size {
                continue;
            }

            let left_max = get_max_magnitude(&data[(i - n)..i]);
            let right_max = get_max_magnitude(&data[(i + 1)..(i + n + 1)]);

            let center = data[i];
            if center > left_max && center > right_max {
                self.peaks.push(i);
            }
        }
    }

    pub fn divide_into_regions(&mut self, data: &[f64]) -> (&[[usize; 2]], &[usize]) {
        self.detect_peaks(data);

        let num_peaks = self.peaks.len();
        if num_peaks == 0 {
            return (&self.none_region, &self.none_peak);
        }

        self.borders[0] = 0;
        self.borders[num_peaks] = self.win_size;

        for i in 0..(num_peaks - 1) {
            let i1 = self.peaks[i];
            let i2 = self.peaks[i + 1];

            // 区間内の最小値のインデックスを得る
            // 空配列はこない
            let min_idx = min_index(&data[i1..i2]).unwrap();
            self.borders[i + 1] = min_idx + i1;
        }

        self.regions.clear();
        for i in 0..num_peaks {
            self.regions.push([self.borders[i], self.borders[i + 1]]);
        }

        (&self.regions, &self.peaks)
    }
}

fn get_max_magnitude(data: &[f64]) -> f64 {
    data.iter()
        .copied()
        .max_by(|a, b| a.total_cmp(b))
        .unwrap_or(0.0)
}

fn min_index(data: &[f64]) -> Option<usize> {
    data.iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
}

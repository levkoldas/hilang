//! DPLL SAT solver with unit propagation and a most-occurrences branching
//! heuristic for SAT-backed domain passes and certificates.
//!
//! Variables are 1-indexed (`1..=vars`); a literal is `+v` or `-v`.

/// A CNF formula over 1-indexed Boolean variables.
#[derive(Debug, Clone, Default)]
pub struct SatFormula {
    pub vars: usize,
    pub clauses: Vec<Vec<i32>>,
}

impl SatFormula {
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocates a fresh 1-indexed Boolean variable.
    pub fn new_var(&mut self) -> i32 {
        self.vars += 1;
        self.vars as i32
    }

    /// Appends a disjunction clause.
    pub fn add(&mut self, lits: impl Into<Vec<i32>>) {
        self.clauses.push(lits.into());
    }

    /// Encodes pairwise at-most-one constraints over `lits`.
    pub fn at_most_one(&mut self, lits: &[i32]) {
        for i in 0..lits.len() {
            for j in (i + 1)..lits.len() {
                self.clauses.push(vec![-lits[i], -lits[j]]);
            }
        }
    }

    /// Encodes exactly-one (`at_least_one` + `at_most_one`).
    pub fn exactly_one(&mut self, lits: &[i32]) {
        self.clauses.push(lits.to_vec());
        self.at_most_one(lits);
    }

    /// Checks whether `assign` (`assign[v]` for `1..=vars`) satisfies all clauses.
    pub fn satisfies(&self, assign: &[bool]) -> bool {
        self.clauses.iter().all(|c| {
            c.iter().any(|&l| {
                let v = l.unsigned_abs() as usize;
                v < assign.len() && assign[v] == (l > 0)
            })
        })
    }

    /// Solves the formula via DPLL with occurrence lists, unit propagation,
    /// and a most-occurrences branching heuristic (ties broken by variable index,
    /// trying `true` first).
    pub fn solve(&self) -> Option<Vec<bool>> {
        if self.clauses.is_empty() {
            let mut out = vec![false; self.vars + 1];
            for slot in out.iter_mut().skip(1) {
                *slot = true;
            }
            return Some(out);
        }
        let vars = self.vars;
        let n_clauses = self.clauses.len();
        let mut s = Dpll {
            clauses: &self.clauses,
            vars,
            unsatisfied: n_clauses,
            offsets: vec![0usize; 2 * vars + 2],
            clauses_by_lit: Vec::new(),
            value: vec![0i8; vars + 1],
            count: vec![0usize; vars + 1],
            state: vec![ClauseState::default(); n_clauses],
            trail: Vec::with_capacity(vars.min(n_clauses)),
            units: Vec::new(),
        };

        for (i, c) in self.clauses.iter().enumerate() {
            if c.is_empty() {
                return None;
            }
            if c.len() == 1 {
                s.units.push(i);
            }
            s.state[i].not_false = c.len();
            for &l in c {
                let idx = (vars as i32 + l) as usize;
                s.offsets[idx] += 1;
                s.count[l.unsigned_abs() as usize] += 1;
            }
        }

        let mut total = 0usize;
        for slot in &mut s.offsets {
            total += *slot;
            *slot = total;
        }
        s.clauses_by_lit = vec![0usize; total];
        for (i, c) in self.clauses.iter().enumerate().rev() {
            for &l in c {
                let j = (vars as i32 + l) as usize;
                s.offsets[j] -= 1;
                s.clauses_by_lit[s.offsets[j]] = i;
            }
        }

        if !s.search() {
            return None;
        }
        let mut out = vec![false; s.value.len()];
        for v in 1..out.len() {
            out[v] = s.value[v] >= 0;
        }
        Some(out)
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct ClauseState {
    not_false: usize,
    true_lits: usize,
}

struct Dpll<'a> {
    clauses: &'a [Vec<i32>],
    vars: usize,
    unsatisfied: usize,
    offsets: Vec<usize>,
    clauses_by_lit: Vec<usize>,
    value: Vec<i8>,
    count: Vec<usize>,
    state: Vec<ClauseState>,
    trail: Vec<i32>,
    units: Vec<usize>,
}

impl<'a> Dpll<'a> {
    #[inline]
    fn occ_range(&self, l: i32) -> std::ops::Range<usize> {
        let i = (self.vars as i32 + l) as usize;
        self.offsets[i]..self.offsets[i + 1]
    }

    fn assign(&mut self, l: i32) {
        let v = l.unsigned_abs() as usize;
        self.value[v] = if l > 0 { 1 } else { -1 };
        self.trail.push(l);

        let pos_range = self.occ_range(l);
        for idx in pos_range {
            let c = self.clauses_by_lit[idx];
            if self.state[c].true_lits == 0 {
                self.unsatisfied -= 1;
                for &x in &self.clauses[c] {
                    self.count[x.unsigned_abs() as usize] -= 1;
                }
            }
            self.state[c].true_lits += 1;
        }

        let neg_range = self.occ_range(-l);
        for idx in neg_range {
            let c = self.clauses_by_lit[idx];
            self.state[c].not_false -= 1;
            if self.state[c].true_lits == 0 && self.state[c].not_false <= 1 {
                self.units.push(c);
            }
        }
    }

    fn undo(&mut self, mark: usize) {
        for i in (mark..self.trail.len()).rev() {
            let l = self.trail[i];
            self.value[l.unsigned_abs() as usize] = 0;

            let neg_range = self.occ_range(-l);
            for idx in neg_range {
                let c = self.clauses_by_lit[idx];
                self.state[c].not_false += 1;
            }

            let pos_range = self.occ_range(l);
            for idx in pos_range {
                let c = self.clauses_by_lit[idx];
                self.state[c].true_lits -= 1;
                if self.state[c].true_lits == 0 {
                    self.unsatisfied += 1;
                    for &x in &self.clauses[c] {
                        self.count[x.unsigned_abs() as usize] += 1;
                    }
                }
            }
        }
        self.trail.truncate(mark);
    }

    fn propagate(&mut self) -> bool {
        while let Some(c) = self.units.pop() {
            let st = self.state[c];
            if st.true_lits != 0 {
                continue;
            }
            if st.not_false == 0 {
                self.units.clear();
                return false;
            }
            let unit_lit = self.clauses[c]
                .iter()
                .copied()
                .find(|&l| self.value[l.unsigned_abs() as usize] == 0);
            if let Some(l) = unit_lit {
                self.assign(l);
            }
        }
        true
    }

    fn search(&mut self) -> bool {
        if !self.propagate() {
            return false;
        }
        if self.unsatisfied == 0 {
            return true;
        }
        let mut best = 0usize;
        let mut weight = 0usize;
        for v in 1..self.count.len() {
            if self.value[v] == 0 && self.count[v] > weight {
                best = v;
                weight = self.count[v];
            }
        }
        let mark = self.trail.len();
        self.assign(best as i32);
        if self.search() {
            return true;
        }
        self.undo(mark);
        self.assign(-(best as i32));
        self.search()
    }
}

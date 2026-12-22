//! Dead allocation and total-call erasure via the nested fixpoint
//! `Free = νX. μY.` with precise/imprecise blame and world merging.

use crate::calls::total_call;
use crate::graph::VgOp;
use crate::prover::{PNode, Prover};

/// Result of [`Prover::erase_dead_allocations`].
pub(crate) struct ErasedGraph {
    pub nodes: Vec<PNode>,
    pub unions: Vec<(u32, u32)>,
    pub a: u32,
    pub b: u32,
}

impl Prover {
    /// Erases allocations of constant size and total zero-write calls that
    /// neither root observes. Returns [`ErasedGraph`] when at least one
    /// allocation/call is erased.
    pub(crate) fn erase_dead_allocations(&self, a: u32, b: u32) -> Option<ErasedGraph> {
        let n = self.nodes.len();
        let mut root = vec![0u32; n];
        let mut head = vec![0u32; n];
        let mut next = vec![0u32; n];
        for i in (0..n).rev() {
            let r = self.find(i as u32);
            root[i] = r;
            next[i] = head[r as usize];
            head[r as usize] = (i as u32) + 1;
        }

        fn all_members(
            head: &[u32],
            next: &[u32],
            c: u32,
            mut f: impl FnMut(u32) -> bool,
        ) -> bool {
            let mut link = head[c as usize];
            while link != 0 {
                let m = link - 1;
                if !f(m) {
                    return false;
                }
                link = next[m as usize];
            }
            true
        }

        let has_const = |c: u32| -> bool {
            !all_members(&head, &next, c, |m| self.nodes[m as usize].op != VgOp::Const)
        };

        let is_alloc = |m: u32| -> bool {
            let nd = &self.nodes[m as usize];
            nd.op == VgOp::Alloc && nd.kids.len() >= 2 && has_const(root[nd.kids[1] as usize])
        };
        let erasable = |m: u32| -> bool { is_alloc(m) || total_call(&self.nodes[m as usize]) };

        let mut erased = vec![false; n];
        let mut fresh = vec![false; n];
        let mut found = false;
        for i in 0..n {
            let iu = i as u32;
            if root[i] == iu
                && matches!(self.nodes[i].op, VgOp::Alloc | VgOp::Call)
                && all_members(&head, &next, iu, erasable)
            {
                erased[i] = true;
                found = true;
                fresh[i] =
                    !all_members(&head, &next, iu, |m| self.nodes[m as usize].op != VgOp::Alloc);
            }
        }
        if !found {
            return None;
        }

        let is_proj = |x: u32, imm: u64| -> bool {
            let nd = &self.nodes[x as usize];
            nd.op == VgOp::Proj && nd.imm == imm && nd.kids.len() == 1
        };

        let mut ptr_of = vec![0u32; n]; // pointer class -> allocation class + 1
        let mut never = vec![false; n];
        let mut store_of = vec![false; n];
        let mut need = vec![0i32; n];
        let mut or_node = vec![false; n];
        let mut in_x = vec![false; n];
        let mut in_y = vec![false; n];
        let mut acc = vec![false; n];
        let mut user_count = vec![0u32; n + 1];
        let mut queue: Vec<u32> = Vec::new();

        loop {
            ptr_of.fill(0);
            for i in 0..n {
                if is_proj(i as u32, 0) {
                    let eff_c = root[self.nodes[i].kids[0] as usize];
                    if erased[eff_c as usize] {
                        ptr_of[root[i] as usize] = eff_c + 1;
                    }
                }
            }

            let erased_member = |m: u32, erased: &[bool], ptr_of: &[u32]| -> bool {
                let nd = &self.nodes[m as usize];
                match nd.op {
                    VgOp::Alloc | VgOp::Call => erased[root[m as usize] as usize],
                    VgOp::Store if nd.kids.len() >= 4 => {
                        let p = ptr_of[root[nd.kids[1] as usize] as usize];
                        p != 0 && fresh[(p - 1) as usize]
                    }
                    _ => false,
                }
            };

            store_of.fill(false);
            for i in 0..n {
                if self.nodes[i].op == VgOp::Store && erased_member(i as u32, &erased, &ptr_of) {
                    store_of[root[i] as usize] = true;
                }
            }

            for c in 0..n {
                never[c] = erased[c] || store_of[c] || ptr_of[c] != 0;
            }

            let special = |x: u32, erased: &[bool], store_of: &[bool]| -> bool {
                if !is_proj(x, 1) {
                    return false;
                }
                let ec = root[self.nodes[x as usize].kids[0] as usize] as usize;
                erased[ec] || store_of[ec]
            };

            user_count.fill(0);
            for x in 0..n {
                need[x] = 0;
                or_node[x] = false;
                let nd = &self.nodes[x];
                if never[root[x] as usize] {
                    need[x] = -1;
                } else if special(x as u32, &erased, &store_of) {
                    or_node[x] = true;
                    need[x] = 1;
                    let ec = root[nd.kids[0] as usize];
                    let mut link = head[ec as usize];
                    while link != 0 {
                        let m = link - 1;
                        if erased_member(m, &erased, &ptr_of) {
                            let w0 = root[self.nodes[m as usize].kids[0] as usize] as usize;
                            user_count[w0 + 1] += 1;
                        }
                        link = next[m as usize];
                    }
                } else {
                    for (j, &k) in nd.kids.iter().enumerate() {
                        if never[root[k as usize] as usize] {
                            need[x] = -1;
                            break;
                        }
                        if j == 1 && nd.op == VgOp::Mu && nd.kids.len() == 2 {
                            continue;
                        }
                        need[x] += 1;
                    }
                    if need[x] > 0 {
                        for (j, &k) in nd.kids.iter().enumerate() {
                            if j == 1 && nd.op == VgOp::Mu && nd.kids.len() == 2 {
                                continue;
                            }
                            user_count[root[k as usize] as usize + 1] += 1;
                        }
                    }
                }
            }

            for c in 0..n {
                user_count[c + 1] += user_count[c];
            }
            let mut users = vec![0u32; user_count[n] as usize];
            let mut fill = user_count[..n].to_vec();
            for x in 0..n {
                let nd = &self.nodes[x];
                if need[x] < 0 {
                    continue;
                }
                if or_node[x] {
                    let ec = root[nd.kids[0] as usize];
                    let mut link = head[ec as usize];
                    while link != 0 {
                        let m = link - 1;
                        if erased_member(m, &erased, &ptr_of) {
                            let w0 = root[self.nodes[m as usize].kids[0] as usize] as usize;
                            users[fill[w0] as usize] = x as u32;
                            fill[w0] += 1;
                        }
                        link = next[m as usize];
                    }
                } else if need[x] > 0 {
                    for (j, &k) in nd.kids.iter().enumerate() {
                        if j == 1 && nd.op == VgOp::Mu && nd.kids.len() == 2 {
                            continue;
                        }
                        let kc = root[k as usize] as usize;
                        users[fill[kc] as usize] = x as u32;
                        fill[kc] += 1;
                    }
                }
            }

            let initial = need.clone();
            for c in 0..n {
                in_x[c] = root[c] == c as u32 && !never[c];
            }

            // Nested fixpoint νX. μY.
            loop {
                need.copy_from_slice(&initial);
                in_y.fill(false);
                acc.fill(false);
                queue.clear();

                let admissible = |x: usize, in_x: &[bool]| -> bool {
                    let nd = &self.nodes[x];
                    !(nd.op == VgOp::Mu
                        && nd.kids.len() == 2
                        && !or_node[x]
                        && !in_x[root[nd.kids[1] as usize] as usize])
                };

                for (x, &nd_need) in need.iter().enumerate().take(n) {
                    if nd_need == 0 && admissible(x, &in_x) {
                        queue.push(x as u32);
                    }
                }
                while let Some(x) = queue.pop() {
                    let xu = x as usize;
                    acc[xu] = true;
                    let c = root[xu] as usize;
                    if in_y[c] {
                        continue;
                    }
                    in_y[c] = true;
                    for &u in &users[user_count[c] as usize..user_count[c + 1] as usize] {
                        let uu = u as usize;
                        if need[uu] <= 0 {
                            continue;
                        }
                        if or_node[uu] {
                            need[uu] = 0;
                            queue.push(u);
                        } else {
                            need[uu] -= 1;
                            if need[uu] == 0 && admissible(uu, &in_x) {
                                queue.push(u);
                            }
                        }
                    }
                }

                let mut stable = true;
                for c in 0..n {
                    if in_x[c] != in_y[c] {
                        stable = false;
                        in_x[c] = in_y[c];
                    }
                }
                if stable {
                    break;
                }
            }

            let ra = root[a as usize];
            let rb = root[b as usize];
            if in_y[ra as usize] && in_y[rb as usize] {
                break;
            }

            // Blame allocations needed by the roots.
            let mut blamed = false;
            let mut kids_buf: Vec<u32> = Vec::new();
            for precise in [true, false] {
                let mut seen = vec![false; n];
                let mut stack: Vec<u32> = Vec::new();
                for r in [ra, rb] {
                    if !in_y[r as usize] && !seen[r as usize] {
                        seen[r as usize] = true;
                        stack.push(r);
                    }
                }
                while let Some(c) = stack.pop() {
                    let mut indirect = false;
                    if precise {
                        let mut link = head[c as usize];
                        while link != 0 {
                            let x = link - 1;
                            kids_buf.clear();
                            if !special(x, &erased, &store_of) {
                                kids_buf.extend_from_slice(&self.nodes[x as usize].kids);
                            } else {
                                let ec = root[self.nodes[x as usize].kids[0] as usize];
                                let mut mlink = head[ec as usize];
                                while mlink != 0 {
                                    let m = mlink - 1;
                                    if erased_member(m, &erased, &ptr_of) {
                                        kids_buf.push(self.nodes[m as usize].kids[0]);
                                    }
                                    mlink = next[m as usize];
                                }
                            }
                            if !kids_buf.iter().any(|&k| never[root[k as usize] as usize]) {
                                indirect = true;
                                break;
                            }
                            link = next[x as usize];
                        }
                    }
                    let mut link = head[c as usize];
                    while link != 0 {
                        let x = link - 1;
                        kids_buf.clear();
                        if !special(x, &erased, &store_of) {
                            kids_buf.extend_from_slice(&self.nodes[x as usize].kids);
                        } else {
                            let ec = root[self.nodes[x as usize].kids[0] as usize];
                            let mut mlink = head[ec as usize];
                            while mlink != 0 {
                                let m = mlink - 1;
                                if erased_member(m, &erased, &ptr_of) {
                                    kids_buf.push(self.nodes[m as usize].kids[0]);
                                }
                                mlink = next[m as usize];
                            }
                        }
                        let needs_ptr = kids_buf.iter().any(|&k| never[root[k as usize] as usize]);
                        if !(indirect && needs_ptr) {
                            for &k in &kids_buf {
                                let kc = root[k as usize];
                                let kcu = kc as usize;
                                if never[kcu] {
                                    if erased[kcu] {
                                        erased[kcu] = false;
                                        blamed = true;
                                    } else if ptr_of[kcu] != 0 {
                                        erased[(ptr_of[kcu] - 1) as usize] = false;
                                        blamed = true;
                                    } else if store_of[kcu] {
                                        let mut mlink = head[kcu];
                                        while mlink != 0 {
                                            let m = mlink - 1;
                                            let nd = &self.nodes[m as usize];
                                            if nd.op == VgOp::Store && nd.kids.len() >= 4 {
                                                let p = ptr_of[root[nd.kids[1] as usize] as usize];
                                                if p != 0 && fresh[(p - 1) as usize] {
                                                    erased[(p - 1) as usize] = false;
                                                    blamed = true;
                                                }
                                            }
                                            mlink = next[m as usize];
                                        }
                                    }
                                } else if !in_y[kcu] && !seen[kcu] {
                                    seen[kcu] = true;
                                    stack.push(kc);
                                }
                            }
                        }
                        link = next[x as usize];
                    }
                }
                if blamed {
                    break;
                }
            }
            if !blamed || !erased.iter().any(|&e| e) {
                return None;
            }
        }

        // Merge worlds after erased effects with worlds before them.
        let mut merged: Vec<u32> = (0..n as u32).collect();
        fn mfind(merged: &mut [u32], mut c: u32) -> u32 {
            while merged[c as usize] != c {
                let p = merged[c as usize];
                merged[c as usize] = merged[p as usize];
                c = merged[c as usize];
            }
            c
        }

        for x in 0..n {
            if !acc[x] || !or_node[x] {
                continue;
            }
            let ec = root[self.nodes[x].kids[0] as usize];
            let mut mlink = head[ec as usize];
            while mlink != 0 {
                let m = mlink - 1;
                let nd = &self.nodes[m as usize];
                let is_erased = match nd.op {
                    VgOp::Alloc | VgOp::Call => erased[root[m as usize] as usize],
                    VgOp::Store if nd.kids.len() >= 4 => {
                        let p = ptr_of[root[nd.kids[1] as usize] as usize];
                        p != 0 && fresh[(p - 1) as usize]
                    }
                    _ => false,
                };
                if is_erased {
                    let w = root[nd.kids[0] as usize];
                    if in_y[w as usize] {
                        let u = mfind(&mut merged, root[x]);
                        let v = mfind(&mut merged, w);
                        if u != v {
                            merged[u.max(v) as usize] = u.min(v);
                        }
                    }
                }
                mlink = next[m as usize];
            }
        }

        let mut new_id = vec![-1i32; n];
        let mut rep = vec![-1i32; n];
        let mut count = 0i32;
        for x in 0..n {
            if acc[x] && !or_node[x] {
                new_id[x] = count;
                count += 1;
                let c = mfind(&mut merged, root[x]) as usize;
                if rep[c] < 0 {
                    rep[c] = new_id[x];
                }
            }
        }

        let mut nodes = Vec::with_capacity(count as usize);
        let mut unions = Vec::new();
        for x in 0..n {
            if new_id[x] < 0 {
                continue;
            }
            let nd = &self.nodes[x];
            let kids = nd
                .kids
                .iter()
                .map(|&k| {
                    let c = mfind(&mut merged, root[k as usize]) as usize;
                    rep[c] as u32
                })
                .collect();
            nodes.push(PNode {
                op: nd.op,
                imm: nd.imm,
                text: nd.text,
                kids,
            });
            let c = mfind(&mut merged, root[x]) as usize;
            let r = rep[c];
            if r != new_id[x] {
                unions.push((r as u32, new_id[x] as u32));
            }
        }

        let na = rep[mfind(&mut merged, root[a as usize]) as usize] as u32;
        let nb = rep[mfind(&mut merged, root[b as usize]) as usize] as u32;
        Some(ErasedGraph {
            nodes,
            unions,
            a: na,
            b: nb,
        })
    }
}

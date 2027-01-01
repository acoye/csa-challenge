use opencl3::{
    command_queue::CommandQueue,
    context::Context,
    device::{CL_DEVICE_TYPE_GPU, Device, get_all_devices},
    kernel::{ExecuteKernel, Kernel},
    memory::{Buffer, CL_MEM_COPY_HOST_PTR, CL_MEM_READ_ONLY, CL_MEM_READ_WRITE},
    program::Program,
    types::CL_BLOCKING,
};
use std::{
    collections::HashMap,
    io::{self, BufRead, Write},
    ptr,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Connection = [u32; 4];

fn read_row<const N: usize>(input: &mut impl BufRead) -> Result<Option<[u32; N]>> {
    let mut line = String::new();
    input.read_line(&mut line)?;
    if line.trim().is_empty() {
        return Ok(None);
    }
    let mut fields = line.split_whitespace();
    let mut row = [0; N];
    for value in &mut row {
        *value = fields.next().ok_or("missing field")?.parse()?;
    }
    if fields.next().is_some() {
        return Err("extra field".into());
    }
    Ok(Some(row))
}

struct Scanner {
    queue: CommandQueue,
    kernel: Kernel,
    connections: Buffer<[u32; 4]>,
    previous: Buffer<u32>,
    best: Buffer<u32>,
    bounds: Buffer<u32>,
    count: usize,
    ranks: Vec<u32>,
}

impl Scanner {
    fn new(mut edges: Vec<[u32; 4]>, stations: usize) -> Result<Self> {
        let id = get_all_devices(CL_DEVICE_TYPE_GPU)?
            .into_iter()
            .next()
            .ok_or("no OpenCL GPU found")?;
        let context = Context::from_device(&Device::new(id))?;
        let queue = CommandQueue::create_default(&context, 0)?;
        let program = Program::create_and_build_from_source(
            &context,
            include_str!("scan.cl"),
            "-cl-std=CL1.2",
        )?;
        let kernel = Kernel::create(&program, "scan")?;
        // COPY_HOST_PTR copies the uint4 array before returning. All other
        // buffers are device allocations with no borrowed host memory.
        unsafe {
            let buffer = |n| Buffer::create(&context, CL_MEM_READ_WRITE, n, ptr::null_mut());
            Ok(Self {
                queue,
                kernel,
                connections: Buffer::create(
                    &context,
                    CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                    edges.len(),
                    edges.as_mut_ptr().cast(),
                )?,
                previous: buffer(stations)?,
                best: buffer(stations)?,
                bounds: buffer(2)?,
                count: edges.len(),
                ranks: vec![u32::MAX; stations],
            })
        }
    }

    fn scan(&mut self, origin: u32, target: u32, start: u32) -> Result<&[u32]> {
        self.ranks.fill(u32::MAX);
        self.ranks[origin as usize] = 0;
        if origin == target {
            return Ok(&self.ranks);
        }
        let bytes = size_of_val(self.ranks.as_slice());
        let (mut first, mut end) = (0, self.count);
        let mut bounds = [u32::MAX; 2];
        // The in-order queue gives every work-group the same snapshot.
        // Station IDs index both rank buffers and host transfers are blocking.
        unsafe {
            let q = &self.queue;
            q.enqueue_write_buffer(&mut self.best, CL_BLOCKING, 0, &self.ranks, &[])?;
            while first < end {
                q.enqueue_copy_buffer(&self.best, &mut self.previous, 0, 0, bytes, &[])?;
                q.enqueue_fill_buffer(&mut self.bounds, &[u32::MAX], 0, size_of_val(&bounds), &[])?;
                ExecuteKernel::new(&self.kernel)
                    .set_arg(&self.connections)
                    .set_arg(&self.previous)
                    .set_arg(&self.best)
                    .set_arg(&self.bounds)
                    .set_arg(&target)
                    .set_arg(&start)
                    .set_global_work_offset(first)
                    .set_global_work_size(end - first)
                    .enqueue_nd_range(q)?;
                q.enqueue_read_buffer(&self.bounds, CL_BLOCKING, 0, &mut bounds, &[])?;
                // The first possible successor of rank r is at index r.
                // No change leaves the lower bound at UINT_MAX.
                first = bounds[0] as usize;
                end = end.min(bounds[1] as usize);
            }
            q.enqueue_read_buffer(&self.best, CL_BLOCKING, 0, &mut self.ranks, &[])?;
        }
        Ok(&self.ranks)
    }
}

fn index_connections(
    rows: &mut [Connection],
    stations: &HashMap<u32, u32>,
) -> (Vec<usize>, Vec<[u32; 4]>) {
    // Both sorts are stable. Break arrival ties by departure scan order.
    rows.sort_by_key(|row| row[2]);
    let mut order: Vec<_> = (0..rows.len()).collect();
    order.sort_by_key(|&i| rows[i][3]);
    let edges = order
        .iter()
        .map(|&i| {
            let [from, to, depart, _] = rows[i];
            // The cutoff is the highest one-based rank that can feed this train.
            // At equal times the incoming train must occur first in scan order.
            let cutoff = order.partition_point(|&j| (rows[j][3], j) < (depart, i));
            [stations[&from], stations[&to], depart, cutoff as u32]
        })
        .collect();
    (order, edges)
}

fn run(mut input: impl BufRead, mut output: impl Write) -> Result<()> {
    let mut rows: Vec<Connection> = Vec::new();
    let mut stations = HashMap::new();
    while let Some(row) = read_row(&mut input)? {
        if row[2] > row[3] {
            return Err("arrival before departure".into());
        }
        for &id in &row[..2] {
            let index = u32::try_from(stations.len())?;
            stations.entry(id).or_insert(index);
        }
        rows.push(row);
    }
    if rows.len() >= u32::MAX as usize {
        return Err("too many connections for 32-bit ranks".into());
    }

    let (order, edges) = index_connections(&mut rows, &stations);
    let mut scanner = (!rows.is_empty())
        .then(|| Scanner::new(edges, stations.len()))
        .transpose()?;
    while let Some([origin, target, start]) = read_row(&mut input)? {
        let mut route = Vec::new();
        if let (Some(gpu), Some(&src), Some(&dst)) =
            (&mut scanner, stations.get(&origin), stations.get(&target))
        {
            let ranks = gpu.scan(src, dst, start)?;
            let mut rank = ranks[dst as usize];
            while rank != u32::MAX && rank != 0 {
                let row = rows[order[rank as usize - 1]];
                route.push(row);
                let previous = ranks[stations[&row[0]] as usize];
                if previous >= rank {
                    return Err("invalid predecessor chain".into());
                }
                rank = previous;
            }
        }
        if route.is_empty() {
            writeln!(output, "NO_SOLUTION")?;
        } else {
            for [from, to, depart, arrive] in route.iter().rev() {
                writeln!(output, "{from} {to} {depart} {arrive}")?;
            }
            writeln!(output)?;
        }
        output.flush()?;
    }
    Ok(())
}

fn main() -> Result<()> {
    run(io::stdin().lock(), io::stdout().lock())
}

#[test]
fn earlier_connection_wins_a_tie_even_when_found_in_a_later_round() -> Result<()> {
    let input = b"1 4 0 90\n1 2 0 5\n2 3 5 10\n3 4 10 15\n1 4 12 15\n\n1 4 0\n1 4 13\n1 4 1";
    let mut output = Vec::new();
    run(&input[..], &mut output)?;
    assert_eq!(
        output,
        b"1 2 0 5\n2 3 5 10\n3 4 10 15\n\nNO_SOLUTION\n1 4 12 15\n\n"
    );
    Ok(())
}

#[test]
fn simultaneous_transfers_follow_input_order() -> Result<()> {
    let input = b"2 3 1 1\n1 2 1 1\n2 4 1 1\n\n1 3 1\n1 4 1\n1 1 1\n\n";
    let mut output = Vec::new();
    run(&input[..], &mut output)?;
    assert_eq!(output, b"NO_SOLUTION\n1 2 1 1\n2 4 1 1\n\nNO_SOLUTION\n");
    Ok(())
}

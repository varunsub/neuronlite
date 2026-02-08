"""
Operation Scheduler for NeuronLite.

Schedules operations for efficient execution on the accelerator,
considering memory constraints and parallelization opportunities.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
from enum import Enum, auto

from neuronlite.ir.graph import Graph
from neuronlite.ir.node import Node, OpType
from neuronlite.backend.accelerator import AcceleratorModel, MemoryType


class SchedulePolicy(Enum):
    """Scheduling policies."""

    ASAP = auto()  # As Soon As Possible (minimize latency)
    ALAP = auto()  # As Late As Possible (minimize memory)
    MEMORY_AWARE = auto()  # Balance latency and memory


@dataclass
class ScheduledOp:
    """A scheduled operation with timing information."""

    node_name: str
    start_cycle: int
    end_cycle: int
    memory_allocated: int = 0
    memory_freed: int = 0
    compute_unit: int = 0  # Which compute unit executes this


@dataclass
class Schedule:
    """Complete schedule for a graph."""

    operations: List[ScheduledOp]
    total_cycles: int
    peak_memory_bytes: int
    compute_utilization: float  # 0.0 to 1.0

    def summary(self) -> str:
        """Return a human-readable summary."""
        lines = ["Schedule Summary:"]
        lines.append(f"  Total cycles: {self.total_cycles}")
        lines.append(f"  Peak memory: {self.peak_memory_bytes / 1e6:.2f} MB")
        lines.append(f"  Compute utilization: {self.compute_utilization:.1%}")
        lines.append(f"  Operations: {len(self.operations)}")
        return "\n".join(lines)


class Scheduler:
    """
    Schedules operations for execution on the accelerator.

    The scheduler:
    1. Determines execution order respecting data dependencies
    2. Assigns operations to compute units
    3. Manages memory allocation/deallocation
    4. Identifies parallelization opportunities
    """

    def __init__(
        self,
        accelerator: AcceleratorModel,
        policy: SchedulePolicy = SchedulePolicy.MEMORY_AWARE,
    ):
        self.accelerator = accelerator
        self.policy = policy

    def schedule(self, graph: Graph, cycle_estimates: Dict[str, int]) -> Schedule:
        """
        Create a schedule for the graph.

        Args:
            graph: The IR graph to schedule
            cycle_estimates: Estimated cycles for each operation

        Returns:
            Schedule object with timing information
        """
        if self.policy == SchedulePolicy.ASAP:
            return self._schedule_asap(graph, cycle_estimates)
        elif self.policy == SchedulePolicy.ALAP:
            return self._schedule_alap(graph, cycle_estimates)
        else:
            return self._schedule_memory_aware(graph, cycle_estimates)

    def _schedule_asap(
        self, graph: Graph, cycle_estimates: Dict[str, int]
    ) -> Schedule:
        """
        Schedule operations as soon as their inputs are ready.

        Minimizes total execution time but may have high peak memory.
        """
        scheduled_ops: List[ScheduledOp] = []
        node_end_times: Dict[str, int] = {}
        current_time = 0

        # Track memory usage
        live_tensors: Dict[str, int] = {}  # node_name -> size_bytes
        peak_memory = 0
        current_memory = 0

        for node in graph.nodes_in_topological_order():
            if node.op in {OpType.PLACEHOLDER, OpType.CONSTANT}:
                # Inputs/constants are available at cycle 0
                node_end_times[node.name] = 0
                if node.output_type:
                    size = node.output_type.size_bytes() or 0
                    live_tensors[node.name] = size
                    current_memory += size
                    peak_memory = max(peak_memory, current_memory)
                continue

            if node.op == OpType.OUTPUT:
                # Outputs don't need scheduling
                continue

            # Find earliest start time (when all inputs are ready)
            start_time = 0
            for input_name in node.inputs:
                if input_name in node_end_times:
                    start_time = max(start_time, node_end_times[input_name])

            # Get cycle estimate
            cycles = cycle_estimates.get(node.name, 100)

            # Create scheduled operation
            end_time = start_time + cycles
            node_end_times[node.name] = end_time

            # Memory management
            mem_allocated = 0
            mem_freed = 0

            if node.output_type:
                size = node.output_type.size_bytes() or 0
                live_tensors[node.name] = size
                mem_allocated = size
                current_memory += size
                peak_memory = max(peak_memory, current_memory)

            # Free memory for inputs that are no longer needed
            for input_name in node.inputs:
                if input_name in live_tensors:
                    input_node = graph.get_node(input_name)
                    # Check if this is the last use
                    still_needed = False
                    for user_name in input_node._users:
                        if user_name not in node_end_times or user_name == node.name:
                            continue
                        # Check if user comes after current node
                        if graph.get_node(user_name).name not in [s.node_name for s in scheduled_ops]:
                            still_needed = True
                            break

                    if not still_needed and input_name in live_tensors:
                        freed = live_tensors.pop(input_name)
                        mem_freed += freed
                        current_memory -= freed

            scheduled_ops.append(
                ScheduledOp(
                    node_name=node.name,
                    start_cycle=start_time,
                    end_cycle=end_time,
                    memory_allocated=mem_allocated,
                    memory_freed=mem_freed,
                    compute_unit=0,  # Simple single-unit assignment
                )
            )

        # Calculate total cycles and utilization
        total_cycles = max((op.end_cycle for op in scheduled_ops), default=0)
        compute_cycles = sum(op.end_cycle - op.start_cycle for op in scheduled_ops)
        utilization = compute_cycles / (total_cycles * self.accelerator.config.num_compute_units) if total_cycles > 0 else 0

        return Schedule(
            operations=scheduled_ops,
            total_cycles=total_cycles,
            peak_memory_bytes=peak_memory,
            compute_utilization=min(utilization, 1.0),
        )

    def _schedule_alap(
        self, graph: Graph, cycle_estimates: Dict[str, int]
    ) -> Schedule:
        """
        Schedule operations as late as possible.

        Minimizes peak memory usage but may increase latency.
        """
        # First, do ASAP to get total time
        asap_schedule = self._schedule_asap(graph, cycle_estimates)
        total_time = asap_schedule.total_cycles

        # Then schedule backwards from end
        scheduled_ops: List[ScheduledOp] = []
        node_start_times: Dict[str, int] = {}

        # Process in reverse topological order
        nodes = list(reversed(graph.nodes_in_topological_order()))

        for node in nodes:
            if node.op in {OpType.PLACEHOLDER, OpType.CONSTANT, OpType.OUTPUT}:
                continue

            # Find latest end time (before any user needs the result)
            latest_end = total_time
            for user_name in node._users:
                if user_name in node_start_times:
                    latest_end = min(latest_end, node_start_times[user_name])

            cycles = cycle_estimates.get(node.name, 100)
            start_time = latest_end - cycles
            node_start_times[node.name] = start_time

            scheduled_ops.insert(
                0,
                ScheduledOp(
                    node_name=node.name,
                    start_cycle=start_time,
                    end_cycle=latest_end,
                    compute_unit=0,
                ),
            )

        # Recalculate peak memory with new schedule
        peak_memory = self._calculate_peak_memory(graph, scheduled_ops)

        compute_cycles = sum(op.end_cycle - op.start_cycle for op in scheduled_ops)
        utilization = compute_cycles / (total_time * self.accelerator.config.num_compute_units) if total_time > 0 else 0

        return Schedule(
            operations=scheduled_ops,
            total_cycles=total_time,
            peak_memory_bytes=peak_memory,
            compute_utilization=min(utilization, 1.0),
        )

    def _schedule_memory_aware(
        self, graph: Graph, cycle_estimates: Dict[str, int]
    ) -> Schedule:
        """
        Balance latency and memory usage.

        Uses a hybrid approach that considers memory constraints.
        """
        # Start with ASAP schedule
        schedule = self._schedule_asap(graph, cycle_estimates)

        # Check if we exceed memory limits
        hbm_bytes = int(self.accelerator.config.hbm_size_gb * 1024 * 1024 * 1024)

        if schedule.peak_memory_bytes > hbm_bytes * 0.9:  # 90% threshold
            # Fall back to ALAP which uses less memory
            schedule = self._schedule_alap(graph, cycle_estimates)

        return schedule

    def _calculate_peak_memory(
        self, graph: Graph, scheduled_ops: List[ScheduledOp]
    ) -> int:
        """Calculate peak memory usage from a schedule."""
        events: List[Tuple[int, int]] = []  # (cycle, delta)

        for op in scheduled_ops:
            node = graph.get_node(op.node_name)
            if node.output_type:
                size = node.output_type.size_bytes() or 0
                # Allocate at start
                events.append((op.start_cycle, size))
                # Free at end (simplified: free when op completes)
                events.append((op.end_cycle, -size))

        # Sort by cycle
        events.sort(key=lambda x: x[0])

        # Calculate peak
        current = 0
        peak = 0
        for _, delta in events:
            current += delta
            peak = max(peak, current)

        return peak

    def identify_parallel_ops(
        self, graph: Graph, schedule: Schedule
    ) -> List[List[str]]:
        """
        Identify operations that can run in parallel.

        Returns groups of operation names that can execute concurrently.
        """
        parallel_groups: List[List[str]] = []

        # Group by start time
        time_groups: Dict[int, List[str]] = {}
        for op in schedule.operations:
            if op.start_cycle not in time_groups:
                time_groups[op.start_cycle] = []
            time_groups[op.start_cycle].append(op.node_name)

        # Return groups with more than one operation
        for time, ops in sorted(time_groups.items()):
            if len(ops) > 1:
                parallel_groups.append(ops)

        return parallel_groups

"""
CS5250 Final Program - Quantum Dice Duel
Author: Long Dinh

This version can run in two ways:
1. Local simulator mode with AerSimulator.
2. Real IBM Quantum computer mode with QiskitRuntimeService and SamplerV2.

Each die roll uses three qubits. Hadamard gates place the qubits into
superposition, measurement produces a three-bit value, and values 000-101
become dice values 1-6. Values 110 and 111 are rejected and another measured
bit string is used so the die stays fair.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from typing import Deque, Iterable, List, Optional, Tuple

try:
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import AerSimulator
except ImportError as exc:
    raise SystemExit(
        "Missing required packages. Install them with: python3 -m pip install -r requirements.txt"
    ) from exc


@dataclass
class RollResult:
    value: int
    bit_string: str
    attempts: int


@dataclass
class BackendInfo:
    mode: str
    backend_name: str
    last_job_id: Optional[str] = None


def build_quantum_random_bit_circuit(num_qubits: int = 3) -> QuantumCircuit:
    circuit = QuantumCircuit(num_qubits)
    circuit.h(range(num_qubits))
    circuit.measure_all()
    return circuit


def normalize_bit_string(bit_string: object, expected_length: int = 3) -> str:
    text = str(bit_string).replace(" ", "").strip()

    if text.startswith("0x"):
        text = format(int(text, 16), f"0{expected_length}b")

    if len(text) > expected_length:
        text = text[-expected_length:]

    return text.zfill(expected_length)


def expand_counts_to_bit_strings(counts: dict, expected_length: int = 3) -> List[str]:
    bit_strings: List[str] = []

    for bit_string, count in counts.items():
        normalized = normalize_bit_string(bit_string, expected_length)
        bit_strings.extend([normalized] * int(count))

    return bit_strings


def extract_sampler_bit_strings(pub_result: object, expected_length: int = 3) -> List[str]:
    data = getattr(pub_result, "data", None)
    if data is None:
        raise RuntimeError("Sampler result did not contain result data.")

    measured_data = getattr(data, "meas", None)

    if measured_data is None:
        for name in dir(data):
            if name.startswith("_"):
                continue
            candidate = getattr(data, name)
            if hasattr(candidate, "get_bitstrings") or hasattr(candidate, "get_counts"):
                measured_data = candidate
                break

    if measured_data is None:
        raise RuntimeError("Could not find measured bit data in the sampler result.")

    if hasattr(measured_data, "get_bitstrings"):
        return [
            normalize_bit_string(bit_string, expected_length)
            for bit_string in measured_data.get_bitstrings()
        ]

    if hasattr(measured_data, "get_counts"):
        return expand_counts_to_bit_strings(measured_data.get_counts(), expected_length)

    raise RuntimeError("Measured sampler data did not provide bit strings or counts.")


class QuantumBitSource:
    def __init__(
        self,
        mode: str,
        shots: int,
        backend_name: str = "least_busy",
        token: Optional[str] = None,
        instance: Optional[str] = None,
        num_qubits: int = 3,
    ) -> None:
        self.mode = mode
        self.shots = max(shots, 1)
        self.backend_name = backend_name
        self.token = token
        self.instance = instance
        self.num_qubits = num_qubits
        self.buffer: Deque[str] = deque()
        self.info = BackendInfo(mode=mode, backend_name="not selected")

        if self.mode == "simulator":
            self.backend = AerSimulator()
            self.info.backend_name = "AerSimulator"
        elif self.mode == "ibm":
            self.backend = self.load_ibm_backend()
            self.info.backend_name = self.backend.name
        else:
            raise ValueError("mode must be 'simulator' or 'ibm'")

    def load_ibm_backend(self):
        try:
            from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
            from qiskit_ibm_runtime import QiskitRuntimeService
        except ImportError as exc:
            raise SystemExit(
                "IBM Quantum mode requires qiskit-ibm-runtime. Install it with: python3 -m pip install -r requirements.txt"
            ) from exc

        service_kwargs = {"channel": "ibm_quantum_platform"}
        if self.token:
            service_kwargs["token"] = self.token
        if self.instance:
            service_kwargs["instance"] = self.instance

        service = QiskitRuntimeService(**service_kwargs)

        if self.backend_name == "least_busy":
            backend = service.least_busy(
                simulator=False,
                operational=True,
                min_num_qubits=self.num_qubits,
            )
        else:
            backend = service.backend(self.backend_name)

        self.pass_manager = generate_preset_pass_manager(
            backend=backend,
            optimization_level=1,
        )
        return backend

    def fetch_more_bits(self, minimum_needed: int = 1) -> None:
        shots_to_run = max(self.shots, minimum_needed)
        circuit = build_quantum_random_bit_circuit(self.num_qubits)

        if self.mode == "simulator":
            compiled_circuit = transpile(circuit, self.backend)
            result = self.backend.run(
                compiled_circuit,
                shots=shots_to_run,
                memory=True,
            ).result()
            memory = result.get_memory(compiled_circuit)
            self.buffer.extend(
                normalize_bit_string(bit_string, self.num_qubits) for bit_string in memory
            )
            return

        try:
            from qiskit_ibm_runtime import SamplerV2 as Sampler
        except ImportError as exc:
            raise SystemExit(
                "IBM Quantum mode requires qiskit-ibm-runtime. Install it with: python3 -m pip install -r requirements.txt"
            ) from exc

        isa_circuit = self.pass_manager.run(circuit)
        sampler = Sampler(mode=self.backend)
        job = sampler.run([isa_circuit], shots=shots_to_run)
        self.info.last_job_id = job.job_id()
        print(f"Submitted IBM Quantum job: {self.info.last_job_id}")
        print(f"Backend: {self.info.backend_name}")
        print("Waiting for the quantum computer result...")

        result = job.result()
        pub_result = result[0]
        self.buffer.extend(extract_sampler_bit_strings(pub_result, self.num_qubits))

    def next_bit_string(self) -> str:
        if not self.buffer:
            self.fetch_more_bits()
        return self.buffer.popleft()


def roll_quantum_die(bit_source: QuantumBitSource) -> RollResult:
    attempts = 0

    while True:
        attempts += 1
        bit_string = bit_source.next_bit_string()
        raw_value = int(bit_string, 2)

        if raw_value < 6:
            return RollResult(
                value=raw_value + 1,
                bit_string=bit_string,
                attempts=attempts,
            )


def roll_two_quantum_dice(bit_source: QuantumBitSource) -> Tuple[List[RollResult], int]:
    rolls = [roll_quantum_die(bit_source), roll_quantum_die(bit_source)]
    total = sum(roll.value for roll in rolls)
    return rolls, total


def format_rolls(rolls: Iterable[RollResult]) -> str:
    parts = []

    for roll in rolls:
        retry_note = "" if roll.attempts == 1 else f" after {roll.attempts} attempts"
        parts.append(f"{roll.value} from bits {roll.bit_string}{retry_note}")

    return ", ".join(parts)


def play_quantum_dice_duel(
    rounds: int,
    show_circuit: bool,
    bit_source: QuantumBitSource,
) -> None:
    if show_circuit:
        print("Quantum circuit used for each die roll:")
        print(build_quantum_random_bit_circuit(3).draw(output="text"))
        print()

    needed_dice = rounds * 4
    bit_source.fetch_more_bits(minimum_needed=max(bit_source.shots, needed_dice * 3))

    player_score = 0
    computer_score = 0

    print("Quantum Dice Duel")
    print(f"Execution mode: {bit_source.info.mode}")
    print(f"Backend: {bit_source.info.backend_name}")
    if bit_source.info.last_job_id:
        print(f"IBM Quantum Job ID: {bit_source.info.last_job_id}")
    print("Each die is produced by measuring three qubits in superposition.")
    print("The higher total wins each round. Ties give no point.\n")

    for round_number in range(1, rounds + 1):
        player_rolls, player_total = roll_two_quantum_dice(bit_source)
        computer_rolls, computer_total = roll_two_quantum_dice(bit_source)

        print(f"Round {round_number}")
        print(f"  Player:   {format_rolls(player_rolls)} | total = {player_total}")
        print(f"  Computer: {format_rolls(computer_rolls)} | total = {computer_total}")

        if player_total > computer_total:
            player_score += 1
            print("  Result: Player wins the round.\n")
        elif computer_total > player_total:
            computer_score += 1
            print("  Result: Computer wins the round.\n")
        else:
            print("  Result: Tie round.\n")

    print("Final Score")
    print(f"  Player:   {player_score}")
    print(f"  Computer: {computer_score}")

    if player_score > computer_score:
        print("Overall Winner: Player")
    elif computer_score > player_score:
        print("Overall Winner: Computer")
    else:
        print("Overall Winner: Tie")


def save_ibm_account(token: str, instance: Optional[str], overwrite: bool) -> None:
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService
    except ImportError as exc:
        raise SystemExit(
            "IBM account saving requires qiskit-ibm-runtime. Install it with: python3 -m pip install -r requirements.txt"
        ) from exc

    QiskitRuntimeService.save_account(
        channel="ibm_quantum_platform",
        token=token,
        instance=instance,
        overwrite=overwrite,
        set_as_default=True,
    )
    print("IBM Quantum account saved successfully.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CS3650 quantum computing final program")
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="number of rounds to play, default is 3",
    )
    parser.add_argument(
        "--show-circuit",
        action="store_true",
        help="print the quantum circuit before running the game",
    )
    parser.add_argument(
        "--mode",
        choices=["simulator", "ibm"],
        default="simulator",
        help="use local simulator or a real IBM Quantum backend",
    )
    parser.add_argument(
        "--backend",
        default="least_busy",
        help="IBM backend name, or least_busy to auto-select a real operational backend",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=64,
        help="number of quantum measurements to request per backend job, default is 64",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="IBM Quantum API token for one-time use; saving the token first is safer",
    )
    parser.add_argument(
        "--instance",
        default=None,
        help="IBM Quantum Cloud Resource Name, optional but recommended",
    )
    parser.add_argument(
        "--save-ibm-account",
        metavar="TOKEN",
        default=None,
        help="save your IBM Quantum API token locally, then exit",
    )
    parser.add_argument(
        "--overwrite-account",
        action="store_true",
        help="overwrite an existing saved IBM Quantum account",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.save_ibm_account:
        save_ibm_account(
            token=args.save_ibm_account,
            instance=args.instance,
            overwrite=args.overwrite_account,
        )
        return

    if args.rounds < 1:
        raise SystemExit("The number of rounds must be at least 1.")

    if args.shots < 1:
        raise SystemExit("The number of shots must be at least 1.")

    bit_source = QuantumBitSource(
        mode=args.mode,
        shots=args.shots,
        backend_name=args.backend,
        token=args.token,
        instance=args.instance,
    )

    play_quantum_dice_duel(
        rounds=args.rounds,
        show_circuit=args.show_circuit,
        bit_source=bit_source,
    )


if __name__ == "__main__":
    main()

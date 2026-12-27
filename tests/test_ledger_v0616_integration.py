"""Testes de consumidor e integração para o Ledger v0.6.16.

Valida:
  1. Conformidade dos protocolos de interface (`v0616`).
  2. Os 3 ajustes da auditoria estática:
     - `allow_nan=False` em `canonical_json`.
     - Aceitação de `phase in {"JOURNAL_RECORDED", "APPROVAL_PUBLISHED"}` no Ramo B
       de `resume_from_recovery` (e rejeição fail-closed de fases/digests inválidos).
     - Remoção de `if True:` em `quarantine_and_recover_segment`.
  3. Ciclo de vida ponta a ponta (registro -> eventos -> corrupção de cauda ->
     quarentena/recuperação -> aprovação -> pós-aprovação -> auditoria).
  4. Execução integral da suíte canônica `test_ledger_v0616.run_comprehensive_suite`
     em diretório temporário (`tmp_path`).
"""

from __future__ import annotations

import ast
import json
import math
import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import v0616


def _setup_trust_store_and_signers(v0616_mod):
    ts = v0616_mod.AuthorityTrustStore()
    roles = {
        "anchor_authority": "anchor_authority",
        "orchestrator": "orchestrator",
        "observer": "observer",
        "adjudicator": "adjudicator",
        "m4_gate": "m4_gate",
        "approver": "recovery_approver",
    }
    signers = {}
    for pid, role in roles.items():
        signer = v0616_mod.PrincipalSigner.generate(f"principal-{pid}", role)
        ts.register_principal(signer.principal_id, signer.public_key_hex(), [role])
        signers[pid] = signer
    return ts, signers


def test_canonical_json_rejects_nan_and_infinities() -> None:
    """Ajuste estático #1: `canonical_json` deve usar `allow_nan=False`."""
    assert hasattr(v0616, "canonical_json"), "Implementação v0616.canonical_json ausente"
    for bad_val in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            v0616.canonical_json({"metric": bad_val})
    assert v0616.canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'


def test_quarantine_and_recover_segment_has_no_if_true() -> None:
    """Ajuste estático #3: `quarantine_and_recover_segment` não deve conter `if True:`."""
    ledger_src = REPO_ROOT / "v0616" / "ledger_v0616.py"
    assert ledger_src.is_file(), "Implementação v0616/ledger_v0616.py ausente"
    tree = ast.parse(ledger_src.read_text(encoding="utf-8"))
    func_node = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "quarantine_and_recover_segment"
        ),
        None,
    )
    assert func_node is not None, "Função quarantine_and_recover_segment não encontrada"
    for node in ast.walk(func_node):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Constant) and node.test.value is True:
            pytest.fail(f"Encontrado `if True:` morto em quarantine_and_recover_segment (linha {node.lineno})")


def test_resume_from_recovery_branch_b_accepts_journal_recorded_and_fails_closed(
    tmp_path: pathlib.Path,
) -> None:
    """Ajuste estático #2: Ramo B aceita `JOURNAL_RECORDED` quando `.recovery_approved.json` já foi publicado."""
    assert hasattr(v0616, "LedgerV0616"), "Implementação v0616.LedgerV0616 ausente"
    ts, signers = _setup_trust_store_and_signers(v0616)
    anchor_path = str(tmp_path / "anchor_registry.json")
    anc = v0616.AnchorAuthorityService(
        anchor_path,
        ts,
        signers["anchor_authority"],
        allowed_root=str(tmp_path),
    )
    anc.initialize_empty_registry()

    p_orig = str(tmp_path / "primary.jsonl")
    p_quar = str(tmp_path / "primary.quarantine.jsonl")
    p_rec = str(tmp_path / "recovered.jsonl")

    v0616.register_new_ledger(p_orig, anc, ledger_id="led-branch-b-src")
    led = v0616.LedgerV0616(p_orig, anc)
    led.transition("ev-1", "H-1", "CREATE", "INIT", signer=signers["orchestrator"])
    v0616.write_append_fsync(p_orig, b'{"corrupted_tail')

    v0616.quarantine_and_recover_segment(
        p_orig, p_quar, p_rec, anc, recovered_ledger_id="led-branch-b-rec"
    )
    led_rec = v0616.LedgerV0616(p_rec, anc)

    # Simula falha logo após publicar `.recovery_approved.json` (fase APPROVAL_PUBLISHED),
    # depois rebaixa o journal para `JOURNAL_RECORDED` para simular crash entre
    # `write_atomic_exclusive_link(ap_p, ...)` e `write_atomic_replace(ap_op_p, ...)`.
    with pytest.raises(v0616.FaultInjectedError):
        led_rec.resume_from_recovery(signers["approver"], True, fault_at="AFTER_APPROVAL_PUBLISHED")

    ap_op_p = pathlib.Path(v0616.approval_op_journal_path(p_rec))
    jdoc = json.loads(ap_op_p.read_text(encoding="utf-8"))
    assert jdoc["phase"] == "APPROVAL_PUBLISHED"

    # Primeiro verifica que uma fase inválida (ex: ANCHOR_APPROVED com âncora PENDING) continua fail-closed.
    bad_jdoc = {**jdoc, "phase": "ANCHOR_APPROVED"}
    ap_op_p.write_text(v0616.canonical_json(bad_jdoc), encoding="utf-8")
    with pytest.raises(v0616.IntegrityError, match="APPROVAL_JOURNAL_DIGEST_CONFLICT"):
        led_rec.resume_from_recovery(signers["approver"], True)

    # Agora simula exatamente o crash entre publish de ap_p e avanço do journal: phase == JOURNAL_RECORDED.
    crash_jdoc = {**jdoc, "phase": "JOURNAL_RECORDED"}
    ap_op_p.write_text(v0616.canonical_json(crash_jdoc), encoding="utf-8")

    approval = led_rec.resume_from_recovery(signers["approver"], True)
    assert approval["approved"] is True
    assert not ap_op_p.exists()

    audit = led_rec.verify_ledger_integrity()
    assert audit["verified"] is True
    assert audit["anchor_status"] == "APPROVED"
    assert audit["event_count"] == 1


def test_consumer_end_to_end_protocol_and_canonical_suite(tmp_path: pathlib.Path) -> None:
    """Executa contrato de interface + suíte canônica completa (45 checks) em `tmp_path`."""
    assert hasattr(v0616, "LedgerV0616"), "Implementação v0616.LedgerV0616 ausente"
    ts, signers = _setup_trust_store_and_signers(v0616)
    assert isinstance(ts, v0616.TrustStoreProtocol)
    assert isinstance(signers["orchestrator"], v0616.SignerProtocol)

    anc = v0616.AnchorAuthorityService(
        str(tmp_path / "anchor.json"),
        ts,
        signers["anchor_authority"],
        allowed_root=str(tmp_path),
    )
    assert isinstance(anc, v0616.AnchorRegistryProtocol)
    anc.initialize_empty_registry()

    ledger_path = str(tmp_path / "consumer.jsonl")
    v0616.register_new_ledger(ledger_path, anc, ledger_id="led-consumer")
    led = v0616.LedgerV0616(ledger_path, anc)
    assert isinstance(led, v0616.LedgerProtocol)

    from v0616 import test_ledger_v0616

    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    report = test_ledger_v0616.run_comprehensive_suite(str(evidence_dir))
    assert report["all_passed"] is True, [c for c in report["checks"] if c["status"] != "PASSED"]
    assert report["passed"] == report["total"] == 45

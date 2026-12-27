"""Contratos de interface públicos para o Ledger M1/M4 v0.6.16.

Este módulo define as fronteiras de interface (Protocolos e constantes de política)
antes da integração da implementação canônica nos módulos `*_v0616.py`.
"""

from __future__ import annotations

import os
import sys
from typing import Protocol, runtime_checkable

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

POLICY_VERSION = "ocrh-policy-v0.6.16"
AUTHORITY_SCOPE = "ED25519_PER_PRINCIPAL_LOCAL_TRUST_STORE_NOT_EXTERNAL_PKI_OR_HSM"
ANCHOR_DEPLOYMENT_SCOPE = "LOCAL_SIGNED_ANCHOR_FILE_NOT_REMOTE_IMMUTABLE_SERVICE"


@runtime_checkable
class SignerProtocol(Protocol):
    """Contrato de assinante Ed25519 por principal."""

    principal_id: str
    role: str

    def public_key_hex(self) -> str: ...
    def sign_obj(self, domain_tag: str, obj: dict) -> str: ...


@runtime_checkable
class TrustStoreProtocol(Protocol):
    """Contrato do repositório local de chaves públicas e papéis."""

    def register_principal(
        self,
        principal_id: str,
        public_key_hex: str,
        roles: object,
        active: bool = True,
    ) -> None: ...
    def revoke_principal(self, principal_id: str) -> None: ...
    def trust_store_digest(self) -> str: ...
    def verify_action_signature(
        self,
        principal_id: str,
        allowed_roles: object,
        domain_tag: str,
        obj: dict,
        signature_hex: str,
    ) -> dict: ...


@runtime_checkable
class AnchorRegistryProtocol(Protocol):
    """Contrato do serviço de registro de âncoras assinadas localmente."""

    def initialize_empty_registry(self) -> dict: ...
    def get_entry(self, ledger_path: str) -> dict | None: ...
    def reserve_ledger(self, ledger_path: str, ledger_id: str | None = None) -> dict: ...
    def activate_reserved_ledger(self, ledger_path: str, empty_file_sha256: str) -> dict: ...
    def commit_recovery_approval(
        self,
        recovered_path: str,
        manifest_sha256: str,
        recovered_sha256: str,
        recovery_op_id: str,
        approval_digest: str,
    ) -> dict: ...


@runtime_checkable
class LedgerProtocol(Protocol):
    """Contrato operacional público do Ledger v0.6.16."""

    def verify_ledger_integrity(self) -> dict: ...
    def resume_from_recovery(
        self,
        approver_signer: SignerProtocol,
        approved: bool,
        fault_at: str | None = None,
    ) -> dict: ...
    def reconcile_in_flight_tx(self) -> dict: ...
    def register_evidence(
        self,
        ev_id: str,
        h_id: str,
        polarity: str,
        content: str,
        *,
        signer: SignerProtocol,
        namespace: str = "EMPIRICAL_UNVERIFIED",
        fault_at: str | None = None,
    ) -> dict: ...
    def adjudicate_evidence(
        self,
        adj_id: str,
        ev_id: str,
        qualification_status: str,
        adjudication_status: str,
        *,
        signer: SignerProtocol,
        superseded_by_evidence_id: str | None = None,
        fault_at: str | None = None,
    ) -> dict: ...
    def issue_m4_receipt(
        self,
        receipt_id: str,
        h_id: str,
        *,
        signer: SignerProtocol,
        fault_at: str | None = None,
    ) -> dict: ...
    def transition(
        self,
        ev_id: str,
        h_id: str,
        action: str,
        reason_code: str,
        *,
        signer: SignerProtocol,
        receipt_id: str | None = None,
        evidence_ids: list | None = None,
        fault_at: str | None = None,
    ) -> dict: ...


from crypto_and_locks_v0616 import (
    AdjudicationError,
    AuthorityTrustStore,
    FaultInjectedError,
    IntegrityError,
    KernelFileLock,
    MultiKernelFileLock,
    PrincipalSigner,
    canonical_bytes,
    canonical_json,
    sha256_bytes,
    sha256_file,
    sha256_json,
    write_append_fsync,
)
from domain_semantics_v0616 import ProjectionV0616, apply_event_semantic, replay_v0616
from ledger_v0616 import (
    AnchorAuthorityService,
    LedgerV0616,
    activate_reserved_ledger,
    approval_op_journal_path,
    approval_record_path,
    manifest_sidecar_path,
    pending_marker_path,
    quarantine_and_recover_segment,
    recovery_op_journal_path,
    register_new_ledger,
    reserve_new_ledger,
    tx_intent_journal_path,
)

__all__ = [
    "ANCHOR_DEPLOYMENT_SCOPE",
    "AUTHORITY_SCOPE",
    "POLICY_VERSION",
    "AdjudicationError",
    "AnchorAuthorityService",
    "AnchorRegistryProtocol",
    "AuthorityTrustStore",
    "FaultInjectedError",
    "IntegrityError",
    "KernelFileLock",
    "LedgerProtocol",
    "LedgerV0616",
    "MultiKernelFileLock",
    "PrincipalSigner",
    "ProjectionV0616",
    "SignerProtocol",
    "TrustStoreProtocol",
    "activate_reserved_ledger",
    "apply_event_semantic",
    "approval_op_journal_path",
    "approval_record_path",
    "canonical_bytes",
    "canonical_json",
    "manifest_sidecar_path",
    "pending_marker_path",
    "quarantine_and_recover_segment",
    "recovery_op_journal_path",
    "register_new_ledger",
    "replay_v0616",
    "reserve_new_ledger",
    "sha256_bytes",
    "sha256_file",
    "sha256_json",
    "tx_intent_journal_path",
    "write_append_fsync",
]

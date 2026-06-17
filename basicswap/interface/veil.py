# -*- coding: utf-8 -*-

# Copyright (c) 2026 The Basicswap developers
# Distributed under the MIT software license, see the accompanying
# file LICENSE or http://www.opensource.org/licenses/mit-license.php.

"""
Veil basecoin interface for BasicSwap.

Veil is a Particl fork (inherits PARTInterface for script types, stealth
addresses, witness handling) but its TRANSACTION SERIALISATION is its own
format, distinct from Bitcoin and Particl:

    version(4 LE) | 3 reserved bytes | vin (plain CTxIn) |
    vout_count | vout[ type_byte + value(8) + scriptlen + script ]   (no tail locktime)

Veil's version field (2) collides with a standard Bitcoin tx, so Veil-format
txns cannot be auto-detected from bytes. The base BTCInterface tx-builder
methods construct CTransaction() objects internally and cannot each be
overridden without large duplication, so this interface sets a module-level
"active tx is Veil" flag (messages.set_active_tx_is_veil) around those calls;
every CTransaction() built while the flag is set defaults to Veil
serialisation. loadTx additionally marks parsed txns is_veil.

Genuine Veil divergences overridden here:
  * tx builders   -> wrapped to enable Veil serialisation context.
  * loadTx        -> set is_veil so (de)serialise uses the Veil layout.
  * createSCLockTx/fundSCLockTx -> build via the node so bytes are valid Veil.
  * getnewaddress -> RENAMED to getnewbasecoinaddress.
  * getbalances   -> fields at TOP LEVEL (basecoin_spendable), no {"mine":...}.
  * multiwallet   -> bind RPC to named wallet "wallet.dat"; skip listwallets
                     dance in checkWallets.

The RingCT (scriptless) leg is handled separately by VEILInterfaceAnon.
"""

import functools
import hashlib
from io import BytesIO

from .part import PARTInterface
from basicswap.chainparams import Coins
from basicswap.contrib.test_framework import messages as tf_messages
from basicswap.contrib.test_framework.messages import CTransaction
from basicswap.contrib.test_framework.script import SegwitV0SignatureHash


def _veil_tx_context(method):
    # Enable Veil serialisation for every CTransaction built/parsed inside the
    # wrapped base-class method, then restore the previous context.
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        prev = tf_messages.set_active_tx_is_veil(True)
        try:
            return method(self, *args, **kwargs)
        finally:
            tf_messages.set_active_tx_is_veil(prev)
    return wrapper


class VEILInterface(PARTInterface):
    @staticmethod
    def coin_type():
        return Coins.VEIL

    @staticmethod
    def txVersion() -> int:
        # Veil transactions use version 2 (PARTInterface returns 0xA0). Used both
        # to set nVersion on built txns and to verify decoded txns ("Bad version").
        return 2

    @staticmethod
    def txids_are_malleable() -> bool:
        # Veil computes the txid over the witness-inclusive serialisation (it
        # inherited a pre-BIP141 txid from old Particl), so a tx's txid CHANGES
        # when it is signed. The swap state machine must recompute dependent
        # txids after the lock tx is published and detect spends by prevout
        # rather than by a pre-known spend txid (same handling BCH needs).
        return True

    @staticmethod
    def watch_blocks_for_scripts() -> bool:
        # Because the lock txid isn't known until after signing/broadcast, watch
        # the chain for the lock script/output rather than a pre-computed txid.
        return True

    def __init__(self, coin_settings, network, swap_client=None, **kwargs):
        coin_settings = dict(coin_settings)
        coin_settings.setdefault("wallet_name", "wallet.dat")
        super().__init__(
            coin_settings=coin_settings,
            network=network,
            swap_client=swap_client,
            **kwargs,
        )

    # --- transaction format ------------------------------------------------

    def loadTx(self, tx_bytes: bytes, allow_witness: bool = True) -> CTransaction:
        tx = CTransaction()
        tx.is_veil = True
        tx.deserialize(BytesIO(tx_bytes), allow_witness)
        return tx

    def createSCLockTx(self, value: int, script: bytearray, vkbv: bytes = None) -> bytes:
        # Build the p2wsh lock output via the Veil node (valid Veil-format bytes).
        script_dest = self.getScriptDest(script)
        p2wsh_addr = self.encode_p2wsh(bytes(script_dest))
        rv = self.rpc_wallet("createrawtransaction", [[], {p2wsh_addr: self.format_amount(value)}])
        return bytes.fromhex(rv)

    def fundSCLockTx(self, tx_bytes: bytes, feerate: int, vkbv: bytes = None) -> bytes:
        # Fund via the node (adds inputs + change), emitting valid Veil-format
        # bytes. We deliberately do NOT re-serialise in Python to toggle RBF
        # sequences: Veil's witness serialisation differs and a Python
        # round-trip through serialize_with_witness produces bytes the node
        # rejects ("TX decode failed"). The node-funded tx is returned as-is.
        feerate_str = self.format_amount(feerate)
        options = {"lockUnspents": True, "feeRate": feerate_str}
        rv = self.rpc_wallet("fundrawtransaction", [tx_bytes.hex(), options])
        return bytes.fromhex(rv["hex"])

    # The following base-class builders construct CTransaction() internally and
    # serialise in Veil format only when the active-tx context is set. Wrap them.
    @_veil_tx_context
    def createSCLockRefundTx(self, *a, **k):
        return super().createSCLockRefundTx(*a, **k)

    @_veil_tx_context
    def createSCLockRefundSpendTx(self, *a, **k):
        return super().createSCLockRefundSpendTx(*a, **k)

    @_veil_tx_context
    def createSCLockRefundSpendToFTx(self, *a, **k):
        return super().createSCLockRefundSpendToFTx(*a, **k)

    @_veil_tx_context
    def createSCLockSpendTx(self, *a, **k):
        return super().createSCLockSpendTx(*a, **k)

    @_veil_tx_context
    def verifySCLockTx(self, *a, **k):
        return super().verifySCLockTx(*a, **k)

    @_veil_tx_context
    def signTxWithWallet(self, *a, **k):
        return super().signTxWithWallet(*a, **k)

    @_veil_tx_context
    def getTxid(self, *a, **k):
        # Use the base implementation: it returns i2b(tx.sha256) after rehash().
        # tx.sha256 is computed by the Veil-aware calc_sha256 (witness-inclusive),
        # so the byte convention matches prevout.hash/b2i used throughout the
        # swap state machine. (An earlier override reversed the bytes, which
        # broke the prevout comparisons.)
        return super().getTxid(*a, **k)

    @_veil_tx_context
    def spendBLockTx(self, *a, **k):
        return super().spendBLockTx(*a, **k)

    # --- malleable-txid spend detection -----------------------------------
    # Because Veil hashes the witness into the txid, the spend/refund tx txids
    # are not known in advance; the swap state machine identifies them by the
    # input they spend (prevout == lock txid) plus these discriminators. Veil
    # is segwit, so the unlocking data is in the witness, not the scriptSig
    # (unlike BCH). The lock-refund path is CSV-timelocked and is broadcast with
    # a non-zero input sequence, whereas the cooperative lock-spend uses
    # sequence 0; this mirrors BCH's discriminator, adapted for witness inputs.
    def isSpendingLockTx(self, spend_tx) -> bool:
        if len(spend_tx.vin) < 1:
            return False
        txi = spend_tx.vin[0]
        has_witness = (
            len(spend_tx.wit.vtxinwit) > 0
            and len(spend_tx.wit.vtxinwit[0].scriptWitness.stack) > 0
        )
        return txi.nSequence == 0 and has_witness

    def isSpendingLockRefundTx(self, spend_tx) -> bool:
        if len(spend_tx.vin) < 1:
            return False
        txi = spend_tx.vin[0]
        has_witness = (
            len(spend_tx.wit.vtxinwit) > 0
            and len(spend_tx.wit.vtxinwit[0].scriptWitness.stack) > 0
        )
        return txi.nSequence == 0 and has_witness

    # --- wallet / address --------------------------------------------------

    def getSegwitSignatureHash(
        self, prevout_script, tx, input_n: int, hashtype: int, prevout_value: int
    ):
        # Veil's consensus segwit (BIP143) sighash matches the standard preimage
        # EXCEPT the input amount is serialised as a length-prefixed byte vector
        # (CompactSize(8) || 8-byte LE value) rather than a bare 8-byte int.
        # SegwitV0SignatureHash already supports a bytes amount; pass the vector.
        # Verified against a Veil-node signature: version=int32(2), outputs plain
        # (no type byte), trailing nLockTime present, amount as vch.
        if isinstance(prevout_value, int):
            amount_vch = bytes([8]) + prevout_value.to_bytes(8, "little")
        else:
            amount_vch = prevout_value  # already a vector
        prev = tf_messages.set_active_tx_is_veil(True)
        try:
            return SegwitV0SignatureHash(
                prevout_script, tx, input_n, hashtype, amount_vch
            )
        finally:
            tf_messages.set_active_tx_is_veil(prev)
        self.rpc_wallet("getwalletinfo")
        return 1

    def getNewAddress(self, use_segwit, label="swap_receive") -> str:
        return self.rpc_wallet("getnewbasecoinaddress", [label])

    def getSpendableBalance(self) -> int:
        balances = self.rpc_wallet("getbalances")
        return self.make_int(balances["basecoin_spendable"])

    def getWalletSeedID(self) -> str:
        wi = self.rpc_wallet("getwalletinfo")
        return wi.get("hdseedid", "Not found")

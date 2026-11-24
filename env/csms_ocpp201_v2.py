import asyncio
import logging
import os
import websockets
from datetime import datetime, timezone
from ocpp.routing import on
from ocpp.v201 import ChargePoint as cp
from ocpp.v201 import call_result, call
from ocpp.v201.enums import (
    RegistrationStatusEnumType,
    AuthorizationStatusEnumType,
    TransactionEventEnumType,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [CSMS] %(message)s")

# ---- normal-data sweep v2 (env-driven, same per-session control-file pattern
# as Attack/A4/csms_ocpp201_attack.py's A4_MODE_FILE, but for a REAL stop
# instead of an attack). Read fresh on every TransactionEvent(Started) so one
# long-lived CSMS process can serve many sequential sessions, each with its
# own stop_reason/delay written by scripts/collect_v2.sh just before it
# starts that session's manager.
CTRL_FILE = os.environ.get("NORMAL_V2_CTRL_FILE", "/root/data/_normalv2_session_ctrl")


class ChargePoint(cp):

    @on("BootNotification")
    async def on_boot_notification(self, charging_station, reason, **kwargs):
        logging.info(f"BootNotification: model={charging_station.get('model','?')}, reason={reason}")
        return call_result.BootNotification(
            current_time=datetime.now(timezone.utc).isoformat(),
            interval=300,
            status=RegistrationStatusEnumType.accepted,
        )

    @on("Heartbeat")
    async def on_heartbeat(self, **kwargs):
        return call_result.Heartbeat(current_time=datetime.now(timezone.utc).isoformat())

    @on("StatusNotification")
    async def on_status_notification(self, timestamp, connector_status, evse_id, connector_id, **kwargs):
        logging.info(f"StatusNotification: evse={evse_id} connector={connector_id} status={connector_status}")
        return call_result.StatusNotification()

    @on("TransactionEvent")
    async def on_transaction_event(self, event_type, timestamp, trigger_reason, seq_no, transaction_info, **kwargs):
        logging.info(f"TransactionEvent: type={event_type} trigger={trigger_reason}")
        result = call_result.TransactionEvent()
        if event_type == TransactionEventEnumType.started:
            result.id_token_info = {"status": AuthorizationStatusEnumType.accepted}
            txid = None
            if isinstance(transaction_info, dict):
                txid = transaction_info.get("transactionId") or transaction_info.get("transaction_id")
            else:
                txid = getattr(transaction_info, "transaction_id", None)
            stop_reason, delay = "Natural", None
            try:
                raw = open(CTRL_FILE).read().split()
                if len(raw) == 2:
                    stop_reason, delay = raw[0], float(raw[1])
            except Exception:
                pass
            if stop_reason == "RemoteStop" and delay is not None and txid:
                asyncio.create_task(self._remote_stop(txid, delay))
        return result

    async def _remote_stop(self, txid, delay):
        try:
            await asyncio.sleep(delay)
            logging.info(f"NORMAL_V2 RemoteStop: sending RequestStopTransaction txid={txid} (after {delay:.0f}s)")
            resp = await self.call(call.RequestStopTransaction(transaction_id=txid))
            logging.info(f"NORMAL_V2 RemoteStop -> {resp}")
        except Exception as e:
            logging.error(f"NORMAL_V2 RemoteStop error (tx={txid}): {e!r}")

    @on("Authorize")
    async def on_authorize(self, id_token, **kwargs):
        logging.info(f"Authorize: {id_token}")
        return call_result.Authorize(
            id_token_info={"status": AuthorizationStatusEnumType.accepted}
        )

    @on("NotifyReport")
    async def on_notify_report(self, request_id, generated_at, seq_no, **kwargs):
        return call_result.NotifyReport()

    @on("NotifyChargingLimit")
    async def on_notify_charging_limit(self, charging_limit, **kwargs):
        return call_result.NotifyChargingLimit()

    @on("MeterValues")
    async def on_meter_values(self, evse_id, meter_value, **kwargs):
        logging.info(f"MeterValues: evse={evse_id}")
        return call_result.MeterValues()

    @on("SecurityEventNotification")
    async def on_security_event(self, type, timestamp, **kwargs):
        return call_result.SecurityEventNotification()

    @on("LogStatusNotification")
    async def on_log_status(self, status, **kwargs):
        return call_result.LogStatusNotification()

    @on("FirmwareStatusNotification")
    async def on_firmware_status(self, status, **kwargs):
        return call_result.FirmwareStatusNotification()

    @on("Get15118EVCertificate")
    async def on_get_15118_ev_cert(self, iso15118_schema_version, action, exi_request, **kwargs):
        logging.info(f"Get15118EVCertificate: action={action}")
        return call_result.Get15118EVCertificate(status="Accepted", exi_response="")

    @on("NotifyEVChargingNeeds")
    async def on_notify_ev_charging_needs(self, evse_id, charging_needs, **kwargs):
        logging.info(f"NotifyEVChargingNeeds: evse={evse_id}")
        return call_result.NotifyEVChargingNeeds(status="Accepted")

    @on("GetCertificateStatus")
    async def on_get_certificate_status(self, ocsp_request_data, **kwargs):
        logging.info("GetCertificateStatus request received - Good response")
        return call_result.GetCertificateStatus(status="Accepted")

    @on("SignCertificate")
    async def on_sign_certificate(self, csr, **kwargs):
        return call_result.SignCertificate(status="Accepted")

    @on("GetInstalledCertificateIds")
    async def on_get_installed_cert_ids(self, certificate_type, **kwargs):
        return call_result.GetInstalledCertificateIds(status="Accepted")


async def on_connect(websocket):
    cp_id = websocket.request.path.strip("/")
    logging.info(f"Charger connected: {cp_id}")
    charge_point = ChargePoint(cp_id, websocket)
    await charge_point.start()


async def main():
    logging.info("OCPP 2.0.1 CSMS (normal-data sweep v2) started - ws://0.0.0.0:9000")
    async with websockets.serve(
        on_connect,
        "0.0.0.0",
        9000,
        subprotocols=["ocpp2.0.1"],
        ping_interval=None,
    ):
        logging.info(f"CSMS waiting (Ctrl+C to stop), ctrl_file={CTRL_FILE}")
        await asyncio.Future()


asyncio.run(main())

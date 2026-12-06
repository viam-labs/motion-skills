"""A sequence's window and the recorder's samples, through the Viam data client."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timezone

from viam.app.viam_client import ViamClient
from viam.rpc.dial import DialOptions

from .fit import FitError


@dataclass
class Recording:
    start_s: float  # epoch seconds
    end_s: float
    samples: list[dict]  # t in seconds since start_s


class SequenceReader:
    def __init__(self, api_key: str, api_key_id: str, part_id: str, org_id: str):
        self.key, self.key_id, self.part_id, self.org_id = api_key, api_key_id, part_id, org_id

    async def read(self, sequence_id: str, recorder: str) -> Recording:
        client = await ViamClient.create_from_dial_options(DialOptions.with_api_key(self.key, self.key_id))
        try:
            data = client.data_client
            seq = await data.get_sequence(sequence_id)
            if seq.part_id != self.part_id:
                raise FitError(f"sequence {sequence_id} is from another part")
            start, end = seq.start_time.ToDatetime(tzinfo=timezone.utc), seq.end_time.ToDatetime(tzinfo=timezone.utc)
            docs = await data.tabular_data_by_mql(self.org_id, [
                {"$match": {"part_id": self.part_id, "component_name": recorder, "method_name": "Readings",
                            "time_requested": {"$gte": start, "$lte": end}}},
                {"$sort": {"time_requested": 1}},
            ])
        finally:
            client.close()
        t0 = start.timestamp()
        # bson gives naive UTC datetimes; readings come back as floats, phase is an int
        if any("phase" not in d["data"]["readings"] for d in docs):
            raise FitError("recorder readings have no phase (wrong recorder?)")
        samples = [{**d["data"]["readings"], "phase": int(d["data"]["readings"]["phase"]),
                    "t": d["time_requested"].replace(tzinfo=timezone.utc).timestamp() - t0}
                   for d in docs]
        return Recording(t0, end.timestamp(), samples)

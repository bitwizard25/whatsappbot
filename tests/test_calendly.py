import json
import httpx
import pytest

from app.integrations.calendly import (
    CalendlyClient,
    CalendlySlotUnavailableError,
    LocalMockCalendlyClient,
)


async def test_calendly_list_available_slots():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/event_type_available_times"
        assert request.headers["authorization"] == "Bearer test-token"
        return httpx.Response(
            200,
            json={
                "collection": [
                    {
                        "status": "available",
                        "invitees_remaining": 1,
                        "start_time": "2026-12-20T05:00:00Z",
                        "scheduling_url": "https://calendly.com/clinic/video/2026-12-20T05:00:00Z",
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    client = CalendlyClient(api_token="test-token", transport=transport)
    slots = await client.list_available_slots(
        event_type_uri="https://api.calendly.com/event_types/EV1",
        start_time="2026-12-20T00:00:00Z",
        end_time="2026-12-21T00:00:00Z",
    )
    assert len(slots) == 1
    assert slots[0].start_time == "2026-12-20T05:00:00Z"


async def test_calendly_create_invitee_booking_extracts_join_url():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/invitees"
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["invitee"]["email"] == "asha@example.com"
        return httpx.Response(
            201,
            json={
                "resource": {
                    "uri": "https://api.calendly.com/scheduled_events/SE1/invitees/IN1",
                    "event": "https://api.calendly.com/scheduled_events/SE1",
                    "reschedule_url": "https://calendly.com/reschedulings/IN1",
                    "cancel_url": "https://calendly.com/cancellations/IN1",
                    "location": {
                        "kind": "google_conference",
                        "join_url": "https://meet.google.com/xyz-1234-abc",
                    },
                }
            },
        )

    client = CalendlyClient(api_token="test-token", transport=httpx.MockTransport(handler))
    booking = await client.create_invitee_booking(
        event_type_uri="https://api.calendly.com/event_types/EV1",
        start_time="2026-12-20T05:00:00Z",
        name="Asha Rao",
        email="asha@example.com",
        phone="+919876543210",
        reason="Fever check",
    )
    assert booking.calendly_event_uri == "https://api.calendly.com/scheduled_events/SE1"
    assert booking.video_join_url == "https://meet.google.com/xyz-1234-abc"
    assert booking.reschedule_url == "https://calendly.com/reschedulings/IN1"


async def test_calendly_slot_conflict_raises_domain_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(409, json={"title": "Already Filled", "message": "Selected time is no longer available"})

    client = CalendlyClient(api_token="test-token", transport=httpx.MockTransport(handler))
    with pytest.raises(CalendlySlotUnavailableError, match="no longer available"):
        await client.create_invitee_booking(
            event_type_uri="https://api.calendly.com/event_types/EV1",
            start_time="2026-12-20T05:00:00Z",
            name="Asha Rao",
            email="asha@example.com",
            phone="+919876543210",
            reason="Fever check",
        )


async def test_local_mock_calendly_client_returns_slots_and_booking():
    mock = LocalMockCalendlyClient()
    slots = await mock.list_available_slots("evt", "2026-12-20T00:00:00Z", "2026-12-21T00:00:00Z")
    assert len(slots) >= 2
    res = await mock.create_invitee_booking(
        event_type_uri="evt",
        start_time=slots[0].start_time,
        name="Asha",
        email="asha@example.com",
        phone="+919876543210",
        reason="Checkup",
    )
    assert res.video_join_url.startswith("https://")

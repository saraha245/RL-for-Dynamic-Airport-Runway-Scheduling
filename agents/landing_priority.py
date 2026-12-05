from environments.runway_env import Action


class LandingPriorityAgent:
    """
    Landing-priority scheduling policy.

    Always processes arriving aircraft before
    departing aircraft.
    """

    name = "Landing Priority"

    def select_action(self, observation):
        landing_count = observation[0]
        takeoff_count = observation[1]

        # Give priority to arriving aircraft.
        if landing_count > 0:
            return int(Action.LAND)

        # Process departures if no arrivals are waiting.
        if takeoff_count > 0:
            return int(Action.TAKEOFF)

        # Both queues are empty.
        return int(Action.IDLE)
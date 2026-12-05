from environments.runway_env import Action


class FCFSAgent:
    """
    First-Come, First-Served scheduling policy.

    Processes the aircraft that has been waiting
    the longest, regardless of operation type.
    """

    name = "FCFS"

    def select_action(self, observation):
        landing_count = observation[0]
        takeoff_count = observation[1]

        longest_landing_wait = observation[2]
        longest_takeoff_wait = observation[3]

        # Both queues are empty.
        if landing_count == 0 and takeoff_count == 0:
            return int(Action.IDLE)

        # Only landing aircraft are waiting.
        if takeoff_count == 0:
            return int(Action.LAND)

        # Only departing aircraft are waiting.
        if landing_count == 0:
            return int(Action.TAKEOFF)

        # Both queues contain aircraft.
        # Break equal waiting-time ties in favor of landings.
        if longest_landing_wait >= longest_takeoff_wait:
            return int(Action.LAND)

        return int(Action.TAKEOFF)
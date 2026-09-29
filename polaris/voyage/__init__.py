"""Voyage execution: a planned route sailed through a forecast, monitored,
and replanned - with the navigator deciding.

The router answers "what is the best route from here to there, on this ice?"
once. A voyage asks the question that follows: the ship is now two days out,
the forecast issued at departure says the ice and the bergs ahead will be
somewhere else by the time she gets there - is the route she is on still the
right one?

  timeline  - a route as positions IN TIME: where the hull is at any hour,
              and the split between the immutable history and the remainder.
  forecast  - the environment issued at departure: sea ice by lead day,
              iceberg tracks and posteriors, and where that forecast ends.
  monitor   - the remaining route checked against that forecast at the
              times the hull will actually reach each point.
  engine    - the voyage state machine: monitoring, hysteresis, proposals
              planned from the current position, and navigator decisions.
              Nothing here changes the active route without an explicit
              approval.

Nothing in this package alters a forecast. The sea-ice model, the drift model
and the Bayesian posterior are consumed exactly as they are served.
"""

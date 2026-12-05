# motion-skills

A Viam module that runs DMP skills on an arm: a client names a skill, a goal (a pose, or an object
found by a vision service) and the skill's params, and the `viam-labs:motion-skills:dmp` service
rolls the skill out, checks it against the live machine and plays it. Milestone 1 of 4; see
`examples/` for simulator configs.

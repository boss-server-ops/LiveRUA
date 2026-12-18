# Security Policy

## Reporting a Vulnerability

If you discover a security or physical-safety vulnerability in LiveRUA (for example, in the interruptible execution harness or real-robot adapter), please do not open a public issue with exploit details. Instead, report it privately to the maintainers via GitHub Security Advisories.

## Physical Robot Safety Notice

When deploying `LiveRUA` on physical hardware (such as a 6-DoF tabletop manipulator):
- Always retain a hardware emergency stop (E-stop) independent of software preemption.
- Verify joint velocity/acceleration limits and soft-settle hold behavior in simulation and low-speed tabletop tests before enabling autonomous execution.
- Never commit API keys, cluster credentials, or private camera recordings to version control.

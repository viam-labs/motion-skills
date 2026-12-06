import asyncio

from viam.module.module import Module

from motion_skills import service
from motion_skills.recorder import Recorder


async def main() -> None:
    module = Module.from_args()
    module.add_model_from_registry(service.Generic.API, service.DmpSkills.MODEL)
    module.add_model_from_registry(Recorder.API, Recorder.MODEL)
    service.MODULE = module  # MachineState reaches the frame system through module.parent
    await module.start()


if __name__ == "__main__":
    asyncio.run(main())

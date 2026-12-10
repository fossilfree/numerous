import faulthandler
import llvmlite.binding as llvm

import os

NUMEROUS_LLVM_DEBUGGING = os.getenv("NUMEROUS_LLVM_DEBUGGING", 0)
if NUMEROUS_LLVM_DEBUGGING:
    faulthandler.enable()
llvm.initialize_native_target()
llvm.initialize_native_asmprinter()


def create_execution_engine():
    target = llvm.Target.from_default_triple()
    machine = target.create_target_machine(jit=True)
    return llvm.create_mcjit_compiler(llvm.parse_assembly(""), machine)


def optimize_module(module, speed_level):
    target = llvm.Target.from_default_triple()
    with target.create_target_machine(jit=True) as machine:
        with llvm.create_pipeline_tuning_options(speed_level=speed_level) as options:
            with llvm.create_pass_builder(machine, options) as builder:
                with builder.getModulePassManager() as passes:
                    passes.run(module, builder)

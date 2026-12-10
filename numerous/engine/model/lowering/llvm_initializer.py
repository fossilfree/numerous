import faulthandler
import llvmlite.binding as llvm

import os

NUMEROUS_LLVM_DEBUGGING = os.getenv("NUMEROUS_LLVM_DEBUGGING", 0)
if NUMEROUS_LLVM_DEBUGGING:
    faulthandler.enable()
llvm.initialize()
llvm.initialize_native_target()
llvm.initialize_native_asmprinter()


def create_execution_engine():
    target = llvm.Target.from_default_triple()
    machine = target.create_target_machine(jit=True)
    return llvm.create_mcjit_compiler(llvm.parse_assembly(""), machine)

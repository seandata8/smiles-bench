#### Preamble ####
# Purpose: Start the CDK (Chemistry Development Kit, a Java library) from Python through JPype, for comparing Python
#          tools with the models (scripts/19-test_python_tools.py, smiles_bench/largest_ring_tools.py)
# Author: Sean Murphy
# Date: 27 November 2026
# Pre-requisites: uv add jpype1; Java installed. The CDK jar (CDK_JAR) is downloaded from the CDK's GitHub release the
#                 first time, checked against its published SHA-256, and kept out of git (other/java/).

import hashlib
import urllib.request

import jpype

from smiles_bench import paths

CDK_JAR = paths.ROOT / "other" / "java" / "cdk-2.14.1.jar"
CDK_URL = "https://github.com/cdk/cdk/releases/download/cdk-2.14.1/cdk-2.14.1.jar"
CDK_SHA256 = "9b7b9b6b64b7cb0aeb9475ac3584a7ce4226fd922a9ebe8ba3da7b7653af2985"  # from the release's checksums file


def smiles_parser():
    """Start Java with the CDK jar (downloading it the first time) and return the CDK's SMILES parser."""
    if not CDK_JAR.exists():
        CDK_JAR.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CDK_URL, CDK_JAR)
    if hashlib.sha256(CDK_JAR.read_bytes()).hexdigest() != CDK_SHA256:
        raise ValueError(f"{CDK_JAR} does not match the CDK release's SHA-256: delete it and run again")
    if not jpype.isJVMStarted():
        jpype.startJVM(classpath=[str(CDK_JAR)])
    builder = jpype.JClass("org.openscience.cdk.silent.SilentChemObjectBuilder").getInstance()
    return jpype.JClass("org.openscience.cdk.smiles.SmilesParser")(builder)

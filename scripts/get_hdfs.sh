#!/usr/bin/env bash
# Download the public, non-licensed preprocessed HDFS event-sequence split.
set -e
cd "$(dirname "$0")/.."
mkdir -p data/hdfs && cd data/hdfs
base="https://raw.githubusercontent.com/d0ng1ee/logdeep/master/data/hdfs"
for f in hdfs_train hdfs_test_normal hdfs_test_abnormal; do
  echo "downloading $f ..."; curl -fsSL "$base/$f" -o "$f"
done
echo "HDFS ready:"; wc -l hdfs_train hdfs_test_normal hdfs_test_abnormal

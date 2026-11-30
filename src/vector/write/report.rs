//! The counts and stage times of one IVF build, as the merger hands them back.

use std::time::Duration;

/// The counts and stage times of the IVF build a merge ran, summed over its vector fields. The
/// `paradedb::ivf_build` log line prints from this value.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VectorBuildReport {
    /// Vectors in the merge's sources.
    pub vectors: u64,
    /// Centroids trained: the target's IVF lists.
    pub lists: u64,
    /// Bytes written to the vector entries, padding included; file headers and the composite
    /// footer are not.
    pub bytes: u64,
    /// Training the centroids.
    pub train: Duration,
    /// Building the router over the centroids.
    pub route: Duration,
    /// Assigning every vector to its clusters, without the encoding and writing that pass does.
    pub assign: Duration,
    /// Everything outside the other three stages: encoding, writing the entries, and setup.
    pub write: Duration,
}

impl VectorBuildReport {
    /// Time spent placing vectors in clusters: the router and the assignment.
    pub fn cluster(&self) -> Duration {
        self.route + self.assign
    }

    /// The build's wall time, which the four stages partition.
    pub fn total(&self) -> Duration {
        self.train + self.route + self.assign + self.write
    }
}

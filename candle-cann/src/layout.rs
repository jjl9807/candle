use crate::{Error, Result};

/// A logical view of a flat CANN buffer. Strides and the offset count elements.
#[derive(Debug)]
pub struct TensorLayout {
    pub(crate) dims: Vec<i64>,
    pub(crate) strides: Vec<i64>,
    pub(crate) offset: i64,
}

fn to_i64(value: usize) -> Result<i64> {
    i64::try_from(value).map_err(|_| Error::SizeOverflow)
}

impl TensorLayout {
    /// Convert a view to the signed representation used by CANN. Bounds are checked against the actual buffer before execution.
    pub fn new(dims: &[usize], strides: &[usize], offset: usize) -> Result<Self> {
        if dims.len() != strides.len() {
            return Err(Error::InvalidLayout("expected one stride per dimension"));
        }
        Ok(Self {
            dims: dims.iter().copied().map(to_i64).collect::<Result<_>>()?,
            strides: strides.iter().copied().map(to_i64).collect::<Result<_>>()?,
            offset: to_i64(offset)?,
        })
    }

    // The view can be transposed, sliced or broadcast. Its last reachable element must fit in the original allocation.
    pub(crate) fn storage_dims(&self, len: usize) -> Result<[i64; 1]> {
        let len = to_i64(len)?;
        if !self.dims.contains(&0) {
            let mut last = self.offset;
            for (&dim, &stride) in self.dims.iter().zip(&self.strides) {
                let span = (dim - 1).checked_mul(stride).ok_or(Error::SizeOverflow)?;
                last = last.checked_add(span).ok_or(Error::SizeOverflow)?;
            }
            if last >= len {
                return Err(Error::InvalidLayout("view exceeds its backing buffer"));
            }
        }
        Ok([len])
    }

    pub(crate) fn contiguous(&self) -> Result<(Self, usize)> {
        let mut strides = vec![0; self.dims.len()];
        let mut count = 1i64;
        for (&dim, stride) in self.dims.iter().zip(&mut strides).rev() {
            *stride = count;
            count = count.checked_mul(dim).ok_or(Error::SizeOverflow)?;
        }
        let layout = Self {
            dims: self.dims.clone(),
            strides,
            offset: 0,
        };
        Ok((
            layout,
            usize::try_from(count).map_err(|_| Error::SizeOverflow)?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_bounds_use_offset_and_strides() -> Result<()> {
        let transposed = TensorLayout::new(&[3, 2], &[1, 3], 3)?;
        assert_eq!(transposed.storage_dims(9)?, [9]);
        assert!(matches!(
            transposed.storage_dims(8),
            Err(Error::InvalidLayout(_))
        ));
        let broadcast = TensorLayout::new(&[4, 3], &[0, 1], 2)?;
        assert_eq!(broadcast.storage_dims(5)?, [5]);
        assert!(broadcast.storage_dims(4).is_err());
        let (output, count) = broadcast.contiguous()?;
        assert_eq!(count, 12);
        assert_eq!(output.strides, [3, 1]);
        assert_eq!(output.offset, 0);
        Ok(())
    }

    #[test]
    fn scalars_and_empty_views_have_different_lengths() -> Result<()> {
        let scalar = TensorLayout::new(&[], &[], 0)?;
        assert_eq!(scalar.contiguous()?.1, 1);
        assert!(scalar.storage_dims(0).is_err());
        let empty = TensorLayout::new(&[0, 3], &[3, 1], 0)?;
        assert_eq!(empty.contiguous()?.1, 0);
        assert_eq!(empty.storage_dims(0)?, [0]);
        Ok(())
    }

    #[test]
    fn reject_invalid_rank_and_overflow() -> Result<()> {
        assert!(matches!(
            TensorLayout::new(&[2, 3], &[1], 0),
            Err(Error::InvalidLayout(_))
        ));
        let large = 1usize << 31;
        let extent = TensorLayout::new(&[large, large, large], &[large; 3], 0)?;
        assert_eq!(extent.storage_dims(1), Err(Error::SizeOverflow));
        let broadcast = TensorLayout::new(&[large, large, large], &[0; 3], 0)?;
        assert!(matches!(broadcast.contiguous(), Err(Error::SizeOverflow)));
        #[cfg(target_pointer_width = "64")]
        assert!(matches!(
            TensorLayout::new(&[1], &[1], usize::MAX),
            Err(Error::SizeOverflow)
        ));
        Ok(())
    }
}

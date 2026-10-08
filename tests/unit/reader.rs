use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "ensight-reader-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, bytes: impl AsRef<[u8]>) -> PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn line(out: &mut Vec<u8>, text: &str) {
    assert!(text.len() <= LINE_LEN);
    let mut bytes = [0u8; LINE_LEN];
    bytes[..text.len()].copy_from_slice(text.as_bytes());
    out.extend_from_slice(&bytes);
}

fn ints(out: &mut Vec<u8>, values: &[i32]) {
    out.extend(values.iter().flat_map(|value| value.to_le_bytes()));
}

fn floats(out: &mut Vec<u8>, values: &[f32]) {
    out.extend(values.iter().flat_map(|value| value.to_le_bytes()));
}

fn geometry_header(out: &mut Vec<u8>, handling: &str) {
    for text in [
        "C Binary",
        "description 1",
        "description 2",
        &format!("node id {handling}"),
        &format!("element id {handling}"),
    ] {
        line(out, text);
    }
}

fn geometry_part(out: &mut Vec<u8>, id: i32, nodes: i32, ids: bool) {
    line(out, "part");
    ints(out, &[id]);
    line(out, &format!("part {id}"));
    line(out, "coordinates");
    ints(out, &[nodes]);
    if ids {
        ints(out, &(1..=nodes).collect::<Vec<_>>());
    }
    floats(out, &(0..3 * nodes).map(|v| v as f32).collect::<Vec<_>>());
}

fn variable_part(out: &mut Vec<u8>, id: i32, values: &[f32], undef: bool) {
    line(out, "part");
    ints(out, &[id]);
    line(
        out,
        if undef {
            "coordinates undef"
        } else {
            "coordinates"
        },
    );
    if undef {
        floats(out, &[-999.0]);
    }
    floats(out, values);
}

#[test]
fn all_connectivity_shapes_and_id_modes_preserve_offsets() {
    let fixture = Fixture::new();
    let fixed = [
        ("point", ElementType::Point),
        ("bar2", ElementType::Bar2),
        ("bar3", ElementType::Bar3),
        ("tria3", ElementType::Tria3),
        ("tria6", ElementType::Tria6),
        ("quad4", ElementType::Quad4),
        ("quad8", ElementType::Quad8),
        ("tetra4", ElementType::Tetra4),
        ("tetra10", ElementType::Tetra10),
        ("pyramid5", ElementType::Pyramid5),
        ("pyramid13", ElementType::Pyramid13),
        ("penta6", ElementType::Penta6),
        ("penta15", ElementType::Penta15),
        ("hexa8", ElementType::Hexa8),
        ("hexa20", ElementType::Hexa20),
    ];
    for handling in ["off", "assign", "given", "ignore"] {
        let ids = matches!(handling, "given" | "ignore");
        let mut bytes = Vec::new();
        geometry_header(&mut bytes, handling);
        line(&mut bytes, "extents");
        floats(&mut bytes, &[0.0; 6]);
        // Coordinates and connectivity cross the BufReader buffer boundary.
        geometry_part(&mut bytes, 7, 1000, ids);
        for &(text, ty) in &fixed {
            line(&mut bytes, text);
            ints(&mut bytes, &[2]);
            if ids {
                ints(&mut bytes, &[42, 43]);
            }
            let count = 2 * ty.nodes_per_element().unwrap();
            ints(&mut bytes, &(1..=count as i32).collect::<Vec<_>>());
        }
        line(&mut bytes, "nsided");
        ints(&mut bytes, &[2]);
        if ids {
            ints(&mut bytes, &[44, 45]);
        }
        ints(&mut bytes, &[3, 4, 1, 2, 3, 4, 5, 6, 7]);
        line(&mut bytes, "nfaced");
        ints(&mut bytes, &[2]);
        if ids {
            ints(&mut bytes, &[46, 47]);
        }
        ints(&mut bytes, &[2, 1, 3, 4, 3, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        geometry_part(&mut bytes, 2, 2, ids);
        let path = fixture.write("geometry", bytes);
        let mut geometry = EnsightGeometryFile::from_file_path(&path, false).unwrap();
        let mut reader = open_reader(&path).unwrap();
        let part = geometry.get_part_by_id(7).unwrap();
        assert_eq!(part.element_blocks.len(), 17);
        assert_eq!(
            part.read_nodes(&mut reader).unwrap(),
            (0..3000).map(|v| v as f32).collect::<Vec<_>>()
        );
        for (block, &(_, ty)) in part.element_blocks.iter().zip(&fixed) {
            assert_eq!(block.element_type, ty);
            assert_eq!(
                block.read_connectivity(&mut reader).unwrap(),
                (1..=2 * ty.nodes_per_element().unwrap() as i32).collect::<Vec<_>>()
            );
        }
        assert_eq!(
            part.element_blocks[15]
                .read_connectivity_nsided(&mut reader)
                .unwrap(),
            (vec![3, 4], (1..=7).collect())
        );
        assert_eq!(
            part.element_blocks[16]
                .read_connectivity_nfaced(&mut reader)
                .unwrap(),
            (vec![2, 1], vec![3, 4, 3], (1..=10).collect())
        );
        assert_eq!(
            geometry
                .get_part_by_id(2)
                .unwrap()
                .read_nodes(&mut reader)
                .unwrap(),
            vec![0., 1., 2., 3., 4., 5.]
        );
        // Public parts may still be reordered: a stale index must not return another part.
        geometry.parts.swap(0, 1);
        assert_eq!(geometry.get_part_by_id(7).unwrap().number_of_nodes, 1000);
        assert!(geometry.get_part_by_id(99).is_none());
    }
}

#[test]
fn variables_keep_component_order_and_reuse_buffers() {
    let fixture = Fixture::new();
    let mut bytes = Vec::new();
    geometry_header(&mut bytes, "off");
    geometry_part(&mut bytes, 7, 3, false);
    geometry_part(&mut bytes, 2, 2, false);
    let geometry = Arc::new(
        EnsightGeometryFile::from_file_path(fixture.write("geometry", bytes), false).unwrap(),
    );
    for ty in [
        VariableType::Scalar,
        VariableType::Vector,
        VariableType::TensorSymm,
        VariableType::TensorAsym,
    ] {
        let mut bytes = Vec::new();
        line(&mut bytes, "description");
        let a = (0..3 * ty.value_count())
            .map(|v| v as f32)
            .collect::<Vec<_>>();
        let b = (0..2 * ty.value_count())
            .map(|v| (100 + v) as f32)
            .collect::<Vec<_>>();
        // Variable part order need not match geometry order.
        variable_part(&mut bytes, 2, &b, false);
        variable_part(&mut bytes, 7, &a, true);
        let path = fixture.write("variable", bytes);
        let variable = EnsightVariableFile::from_file_path(
            path,
            "test".into(),
            VariableLocation::PerNode,
            ty,
            Arc::clone(&geometry),
        )
        .unwrap();
        let mut reader = variable.open().unwrap();
        let mut data = Vec::with_capacity(100);
        let pointer = data.as_ptr();
        assert_eq!(
            variable
                .read_node_data_into(&mut reader, 7, &mut data)
                .unwrap(),
            Some((3, ty.value_count()))
        );
        assert_eq!(data, a);
        assert_eq!(data.as_ptr(), pointer);
        assert_eq!(
            variable
                .read_node_data_into(&mut reader, 2, &mut data)
                .unwrap(),
            Some((2, ty.value_count()))
        );
        assert_eq!(data, b);
        assert_eq!(data.as_ptr(), pointer);
        assert_eq!(
            variable
                .read_node_data(&mut reader, 7)
                .unwrap()
                .unwrap()
                .data,
            a
        );
        assert!(
            variable
                .read_node_data_into(&mut reader, 99, &mut data)
                .unwrap()
                .is_none()
        );
        assert!(data.is_empty());
        assert!(Arc::ptr_eq(&geometry, &variable.geometry_file));
    }
}

#[test]
fn geometry_cache_shares_static_meshes_and_tracks_dynamic_paths() {
    let fixture = Fixture::new();
    for (name, id) in [("geometry.0000", 7), ("geometry.0001", 2)] {
        let mut bytes = Vec::new();
        geometry_header(&mut bytes, "off");
        geometry_part(&mut bytes, id, 1, false);
        fixture.write(name, bytes);
    }
    let mut model =
        EnsightGeometryFileSet::new(fixture.0.clone(), None, "geometry.0000".into(), false);
    let first = model.get_file_shared(0).unwrap();
    assert!(Arc::ptr_eq(
        &first,
        &model.clone().get_file_shared(100).unwrap()
    ));
    model.clear_cache().unwrap();
    assert!(!Arc::ptr_eq(&first, &model.get_file_shared(0).unwrap()));
    model.filename = "geometry.****".into();
    model.timeset = Some(Timeset {
        timeset_id: 1,
        description: None,
        number_of_steps: 2,
        filename_numbers: vec![0, 1],
        time_values: vec![0., 1.],
    });
    assert_eq!(model.get_file_shared(0).unwrap().parts[0].part_id, 7);
    assert_eq!(model.get_file_shared(1).unwrap().parts[0].part_id, 2);
    assert!(model.get_file_shared(2).is_err());
    assert!(model.get_file_shared(usize::MAX).is_err());
    assert_eq!(model.get_file_shared(0).unwrap().parts[0].part_id, 7);
}

#[test]
fn case_parser_preserves_multiline_and_multiple_timesets() {
    let fixture = Fixture::new();
    let path = fixture.write("test.case", "FORMAT\ntype: ensight gold\nGEOMETRY\nmodel: 1 geo.****\nVARIABLE\nscalar per node: 1 p p.****\nvector per node: 2 U U.****\nTIME\ntime set: 1 first\nnumber of steps: 4\nfilename start number: 10\nfilename increment: 2\ntime values: 0 0.1\n0.2 0.3\ntime set: 2 second\nnumber of steps: 3\nfilename numbers: 8\n9 12\ntime values: 1\n2 3\n");
    let case = read_case(path).unwrap();
    assert_eq!(case.timesets[&1].filename_numbers, vec![10, 12, 14, 16]);
    assert_eq!(case.timesets[&1].time_values, vec![0., 0.1, 0.2, 0.3]);
    assert_eq!(case.timesets[&2].filename_numbers, vec![8, 9, 12]);
    assert_eq!(case.timesets[&2].time_values, vec![1., 2., 3.]);
    assert_eq!(case.variables["p"].timeset.as_ref().unwrap().timeset_id, 1);
    assert_eq!(case.variables["U"].timeset.as_ref().unwrap().timeset_id, 2);
    assert!(Arc::ptr_eq(
        &case.geometry_model.cache,
        &case.variables["p"].geometry_model.cache
    ));
    assert!(Arc::ptr_eq(
        &case.geometry_model.cache,
        &case.variables["U"].geometry_model.cache
    ));
    // A final timeset with no values must still be retained.
    let path = fixture.write("empty.case", "GEOMETRY\nmodel: geo\nTIME\ntime set: 8\n");
    assert!(read_case(path).unwrap().timesets.contains_key(&8));
}

#[test]
fn rejects_negative_counts_truncation_and_size_overflow() {
    let fixture = Fixture::new();
    for count in [-1, i32::MAX] {
        let mut bytes = Vec::new();
        geometry_header(&mut bytes, "off");
        line(&mut bytes, "part");
        ints(&mut bytes, &[1]);
        line(&mut bytes, "name");
        line(&mut bytes, "coordinates");
        ints(&mut bytes, &[count]);
        assert!(
            EnsightGeometryFile::from_file_path(fixture.write("bad-geometry", bytes), false)
                .is_err()
        );
    }
    let mut reader = open_reader(&fixture.write("data", [0u8; 4])).unwrap();
    assert!(read_f32_vec(&mut reader, 2).is_err());
    assert!(read_i32_vec(&mut reader, usize::MAX).is_err());
    assert!(skip_bytes(&mut reader, usize::MAX).is_err());
    assert!(sum_counts(&[3, -1]).is_err());
    assert!(checked_product(&[usize::MAX, 4]).is_err());
    assert!(Timeset::filename_numbers_from_arithmetic_sequence(i32::MAX, 2, 1).is_err());
    assert!(Timeset::filename_numbers_from_arithmetic_sequence(i32::MIN, 2, -1).is_err());
}

#[test]
fn bulk_float_reads_preserve_special_value_bits() {
    let fixture = Fixture::new();
    let expected = [
        0u32, 0x80000000, 0x7f800000, 0xff800000, 0x7fc01234, 0x00000001,
    ];
    let bytes = expected
        .iter()
        .flat_map(|bits| bits.to_le_bytes())
        .collect::<Vec<_>>();
    let mut reader = open_reader(&fixture.write("special-floats", bytes)).unwrap();
    let actual = read_f32_vec(&mut reader, expected.len()).unwrap();
    assert_eq!(
        actual
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        expected
    );
}

#[test]
fn peeking_across_buffer_boundary_and_metadata_preserve_position() {
    let fixture = Fixture::new();
    let mut bytes = vec![0u8; 8160];
    line(&mut bytes, "coordinates");
    line(&mut bytes, "part");
    let mut reader = open_reader(&fixture.write("headers", bytes)).unwrap();
    skip_bytes(&mut reader, 8160).unwrap();
    assert_eq!(peek_line(&mut reader).unwrap(), "coordinates");
    assert_eq!(stream_position(&mut reader).unwrap(), 8160);
    assert_eq!(file_len(&mut reader).unwrap(), 8320);
    assert_eq!(stream_position(&mut reader).unwrap(), 8160);
    assert_eq!(read_line(&mut reader).unwrap(), "coordinates");
    assert_eq!(read_line(&mut reader).unwrap(), "part");
    assert!(peek_line(&mut reader).is_err());
}

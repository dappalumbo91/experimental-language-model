#!/usr/bin/env python3
"""Independent layout mirror of elmd/interface.hpp wire structs (ctypes, natural x86-64 alignment).
Prints sizeof and key offsets so the header's static_asserts can be cross-checked WITHOUT a C++ compiler.
Keep in sync with interface.hpp by hand; the contract test (T-C1) should replace this with a real reference parser."""
import ctypes as C, sys
u8,u16,u32,u64,f32=C.c_uint8,C.c_uint16,C.c_uint32,C.c_uint64,C.c_float
K=32  # kMaxLayers
def S(name,fields):
    return type(name,(C.Structure,),{"_fields_":fields})
ClockStamp=S("ClockStamp",[("token_tick",u64),("chunk_tick",u32),("episode_tick",u32),("phase",u32),("reserved0",u32)])
ElmdHeader=S("ElmdHeader",[("magic",u32),("version_major",u16),("version_minor",u16),("msg_type",u16),("flags",u16),("payload_bytes",u32),("seq",u32),("reserved0",u32),("stamp",ClockStamp)])
LayerReport=S("LayerReport",[(n,f32) for n in ["latch_sat_frac","latch_flip_rate","refrac_mean","gate_fire_frac","anchor_fill_frac","clamp_frac","grad_norm"]]+[("anchor_writes",u32),("anchor_evictions",u32),("reserved0",u32)])
ReportFrame=S("ReportFrame",[("header",ElmdHeader),("peak_state_bytes",u64)]+[(n,u32) for n in ["n_layers","n_tokens","status_flags","anchor_requests_applied","anchor_requests_rejected","nan_inf_count","step_time_us","error_check_valid"]]+[(n,f32) for n in ["nll_mean","nll_max","nll_baseline_ema","error_excess_z","reserved1","reserved0"]]+[("layer",LayerReport*K)])
LayerKnobs=S("LayerKnobs",[(n,f32) for n in ["latch_write_thr_offset","anchor_salience_boost","refractory_scale","decay_timescale_scale"]])
KnobFrame=S("KnobFrame",[("header",ElmdHeader)]+[(n,u32) for n in ["mode","layer_mode","effective_chunk","write_enable","learn_enable","flags","reserved0","reserved1"]]+[(n,f32) for n in ["lr_gain","third_factor","exploration_temp","unc_expected","unc_unexpected","belief_shift_kl","surprise_gated"]]+[("surprise_flags",u32)]+[("layer",LayerKnobs*K)])
EpisodeRecordHeader=S("EpisodeRecordHeader",[("episode_id",u64),("start_token_tick",u64)]+[(n,u32) for n in ["n_tokens","state_summary_dim","state_summary_dtype","domain_id","concept_tag_id","flags"]]+[(n,f32) for n in ["nll_mean","nll_max","error_excess_z","reserved0"]])
AnchorSnapshotHeader=S("AnchorSnapshotHeader",[("snapshot_id",u64),("write_tick",u64)]+[(n,u32) for n in ["layer","n_heads","n_slots","head_dim","dtype","n_valid","flags","reserved0"]])
AnchorWriteRequest=S("AnchorWriteRequest",[("request_id",u64),("schema_id",u64)]+[(n,u32) for n in ["layer","slot","payload_kind","n_payload"]]+[("priority",f32),("reserved0",u32)])
CsrGraphHeader=S("CsrGraphHeader",[("magic",u8*8),("num_nodes",u32),("num_edges",u32),("num_rels",u32)])
SchemaRecordHeader=S("SchemaRecordHeader",[("schema_id",u64),("created_tick",u64),("last_review_tick",u64)]+[(n,u32) for n in ["n_vars","n_preconds","n_transform_ops","csr_blob_bytes","support","failures"]]+[("stability_S",f32),("difficulty_D",f32),("domain_mask",u32),("flags",u32)])
PrecondRecord=S("PrecondRecord",[("code",u32),("args",C.c_int32*3)])
TransformOpRecord=S("TransformOpRecord",[("code",u32),("args",C.c_int32*3)])
ScheduleItem=S("ScheduleItem",[("item_id",u64),("episode_id",u64),("schema_id",u64),("due_tick",u64),("kind",u32),("category_id",u32),("priority",f32),("flags",u32)])
PracticeBatchHeader=S("PracticeBatchHeader",[("batch_id",u64),("created_tick",u64),("n_items",u32),("phase",u32),("reserved0",u32),("reserved1",u32)])
PracticeResult=S("PracticeResult",[("item_id",u64),("loss",f32),("error",f32),("recall_fraction",f32),("n_tokens",u32),("flags",u32),("reserved0",u32)])
ALL=[ClockStamp,ElmdHeader,LayerReport,ReportFrame,LayerKnobs,KnobFrame,EpisodeRecordHeader,AnchorSnapshotHeader,AnchorWriteRequest,CsrGraphHeader,SchemaRecordHeader,PrecondRecord,TransformOpRecord,ScheduleItem,PracticeBatchHeader,PracticeResult]
if __name__=="__main__":
    for t in ALL:
        print(f"{t.__name__:22s} sizeof={C.sizeof(t):5d} align={C.alignment(t)}")
    print("ElmdHeader.stamp offset =",ElmdHeader.stamp.offset)
    print("ReportFrame.layer offset =",ReportFrame.layer.offset,"  KnobFrame.layer offset =",KnobFrame.layer.offset)

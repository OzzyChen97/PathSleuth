import sys
import unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'analysis'))
import attention_capture as ac


class AttentionCaptureTests(unittest.TestCase):
    def test_question_offsets_allow_only_surrounding_whitespace(self):
        class Tokenizer:
            def __call__(self,*args,**kwargs):
                return {'input_ids':[1,2,3,4], 'offset_mapping':[(0,1),(1,6),(6,8),(8,9)]}

        self.assertEqual(ac.question_token_span(Tokenizer(),'x What?\nA','What?',[1,2,3,4]),(1,3))
        with self.assertRaises(ValueError):
            ac.question_token_span(Tokenizer(),'x What?AA','What?',[1,2,3,4])
        with self.assertRaises(ValueError):
            ac.question_token_span(Tokenizer(),'x What?\nA','What?',[1,2,4,3])

    def test_query_boundaries_include_only_question(self):
        ids=[8,9,99,10,11,12,20,21,30,31]
        self.assertEqual(ac.find_span(ids,[10,11,12]),(3,6))
        self.assertEqual(ac.splice_span((3,6),2,8),(10,13))
        with self.assertRaises(ValueError):ac.find_span([1,2,1,2],[1,2])
        with self.assertRaises(ValueError):ac.find_span(ids,[100])

    def test_per_head_attention_and_rollout_use_forward_order(self):
        a=torch.eye(4).repeat(2,2,1,1)
        a[0,:,2,:]=torch.tensor([0.,1.,0.,0.])
        a[1,:,3,:]=torch.tensor([0.,0.,1.,0.])
        roll=ac.attention_rollout(a)
        self.assertAlmostEqual(float(roll[3,1]),.25)
        self.assertTrue(torch.allclose(roll.sum(-1),torch.ones(4)))
        stats=ac.summarize_attention(a,1,1,(2,3),3)
        self.assertEqual(stats['readout_head_mass'].shape,(2,2))
        self.assertEqual(stats['question_slot_attention'].shape,(1,1))

    def test_backprojection_normalizes_each_slot_not_each_patch(self):
        routing=np.array([[1.,0.],[1.,0.],[0.,2.],[0.,0.]])
        score=ac.routing_backprojection(np.array([.3,.2]),routing)
        np.testing.assert_allclose(score,[.15,.15,.2,0.])
        self.assertAlmostEqual(score.sum(),.5)
        np.testing.assert_array_equal(ac.routing_backprojection(np.zeros(2),routing),np.zeros(4))

    def test_layer_edge_mask_blocks_only_requested_keys(self):
        mask=ac.edge_mask(6,4,6,[2,3],torch.float32,'cpu')
        self.assertLess(mask[0,0,4,2],-1e10)
        self.assertEqual(mask[0,0,4,1],0)
        self.assertEqual(mask[0,0,3,2],0)
        self.assertLess(mask[0,0,2,3],-1e10)

    def test_real_small_qwen_layer_hook_changes_only_selected_layer(self):
        from transformers import Qwen2Config,Qwen2Model
        cfg=Qwen2Config(vocab_size=40,hidden_size=16,intermediate_size=24,num_hidden_layers=3,
                        num_attention_heads=2,num_key_value_heads=1,attn_implementation='eager')
        torch.manual_seed(0);model=Qwen2Model(cfg).eval()
        x=torch.randn(1,6,16)
        with torch.no_grad():
            clean=model(inputs_embeds=x,output_attentions=True)
            with ac.mask_layers(model.layers,[1],ac.edge_mask(6,4,6,[2,3],x.dtype,'cpu')):
                blocked=model(inputs_embeds=x,output_attentions=True)
            restored=model(inputs_embeds=x,output_attentions=True)
        self.assertEqual(float(blocked.attentions[1][0,:,4:,2:4].abs().max()),0.)
        self.assertTrue(torch.equal(clean.attentions[0],blocked.attentions[0]))
        self.assertTrue(torch.equal(clean.last_hidden_state,restored.last_hidden_state))

    def test_neutral_mask_and_complete_visual_isolation(self):
        from transformers import Qwen2Config,Qwen2Model
        cfg=Qwen2Config(vocab_size=40,hidden_size=16,intermediate_size=24,num_hidden_layers=3,
                        num_attention_heads=2,num_key_value_heads=1,attn_implementation='eager')
        torch.manual_seed(12);model=Qwen2Model(cfg).eval()
        x=torch.randn(1,8,16);changed=x.clone();changed[:,2:4]+=torch.randn(1,2,16)*3
        neutral=torch.full((1,1,8,8),torch.finfo(x.dtype).min).triu(1)
        blocked=ac.edge_mask(8,4,8,[2,3],x.dtype,'cpu')
        with torch.no_grad():
            baseline=model(inputs_embeds=x).last_hidden_state
            altered=model(inputs_embeds=changed).last_hidden_state
            with ac.mask_layers(model.layers,[0,1,2],neutral):
                no_change=model(inputs_embeds=x).last_hidden_state
            with ac.mask_layers(model.layers,[0,1,2],blocked):
                isolated=model(inputs_embeds=x).last_hidden_state
                isolated_changed=model(inputs_embeds=changed).last_hidden_state
        self.assertTrue(torch.equal(baseline,no_change))
        self.assertFalse(torch.equal(baseline[:,-1],altered[:,-1]))
        self.assertTrue(torch.equal(isolated[:,-1],isolated_changed[:,-1]))


if __name__=='__main__':unittest.main()

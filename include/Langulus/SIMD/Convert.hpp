///                                                                           
/// Langulus::SIMD                                                            
/// Copyright (c) 2019 Dimo Markov <team@langulus.com>                        
/// Part of the Langulus framework, see https://langulus.com                  
///                                                                           
/// SPDX-License-Identifier: MIT                                              
///                                                                           
#pragma once
#include "Load.hpp"
#include "Store.hpp"
#include <Langulus/Utils/Roof.hpp>
#include <cstring>

#if LANGULUS_SIMD(128BIT)
   #include "converters/From128f.hpp"
   #include "converters/From128d.hpp"
   #include "converters/From128i.hpp"
#endif
#if LANGULUS_SIMD(256BIT)
   #include "converters/From256f.hpp"
   #include "converters/From256d.hpp"
   #include "converters/From256i.hpp"
#endif
#if LANGULUS_SIMD(512BIT)
   #include "converters/From512f.hpp"
   #include "converters/From512d.hpp"
   #include "converters/From512i.hpp"
#endif


namespace Langulus::SIMD::Inner
{
   /// Used to detect missing SIMD routine                                    
   template<Element>
   constexpr No ConvertSIMD(CT::NotSIMD auto) noexcept { return {}; }

   /// Convert from one register to another                                   
   ///   @tparam TO type of element to convert to                             
   ///   @param in register to convert from                                   
   ///   @return the resulting register, or No if that's not possible         
   ///   @attention this function doesn't guarantee that all elements in      
   ///      'in' will be converted - only the amount that fits in the         
   ///      biggest available hardware register                               
   template<Element TO, size_t COUNT = 0, CT::SIMD R> LANGULUS(INLINED)
   auto ConvertSIMD(R in) noexcept {
      using T = TypeOf<R>;

      if constexpr (Same<T, TO>) {
         LANGULUS_SIMD_VERBOSE("No conversion required");
         return in;
      }
      else
      #if LANGULUS_SIMD(128BIT)
      if constexpr (CT::SIMD128<R>) {
         if      constexpr (CT::Real32<T>)   return ConvertFrom128f<TO, COUNT>(in);
         else if constexpr (CT::Real64<T>)   return ConvertFrom128d<TO>(in);
         else if constexpr (CT::Integer<T>)  return ConvertFrom128i<TO, COUNT>(in);
         else static_assert(false, "Unsupported SIMD128");
      }
      else
      #endif
      #if LANGULUS_SIMD(256BIT)
      if constexpr (CT::SIMD256<R>) {
         if      constexpr (CT::Real32<T>)   return ConvertFrom256f<TO>(in);
         else if constexpr (CT::Real64<T>)   return ConvertFrom256d<TO>(in);
         else if constexpr (CT::Integer<T>)  return ConvertFrom256i<TO>(in);
         else static_assert(false, "Unsupported SIMD256");
      }
      else
      #endif
      #if LANGULUS_SIMD(512BIT)
      if constexpr (CT::SIMD512<R>) {
         if      constexpr (CT::Real32<T>)   return ConvertFrom512f<TO>(in);
         else if constexpr (CT::Real64<T>)   return ConvertFrom512d<TO>(in);
         else if constexpr (CT::Integer<T>)  return ConvertFrom512i<TO>(in);
         else static_assert(false, "Unsupported SIMD512");
      }
      else
      #endif
      static_assert(false, "Can't convert from unsupported");
   }

   /// Convert scalars/arrays at compile-time, if possible                    
   ///   @tparam TO the desired element type                                  
   ///   @param in scalar/vector to convert from                              
   ///   @return std::array or scalar, depending on the input                 
   template<Element TO, size_t COUNT, CT::NotSIMD FROM> LANGULUS(INLINED)
   constexpr auto ConvertConstexpr(FROM const& in) noexcept {
      if constexpr (CT::Vector<FROM>) {
         // Convert from vectors                                        
         static_assert(COUNT > 0 and COUNT <= ExtentOf<FROM>);
         ::std::array<TO, COUNT> result;
         for (size_t i = 0; i < COUNT; ++i)
            result[i] = static_cast<TO>(in[i]);
         return result;
      }
      else {
         // Convert from scalar                                         
         return static_cast<TO>(DenseCast(in));
      }
   }

   template<class FROM, class TO>
   concept WidenToDouble = CT::Real64<TO> and (CT::Real32<FROM>
      or CT::Integer8<FROM> or CT::Integer16<FROM> or CT::SignedInteger32<FROM>);

   template<auto DEF, size_t COUNT, CT::SIMD R, CT::Vector FROM> LANGULUS(INLINED)
   auto LoadConversionLanes(const FROM& in) noexcept {
      using T = TypeOf<FROM>;
      constexpr auto capacity = ExtentOf<R>;
      static_assert(COUNT <= ExtentOf<FROM> and COUNT <= capacity);

      if constexpr (COUNT == ExtentOf<FROM> and COUNT == capacity)
         return Load<DEF>(in);
      else {
         T lanes[capacity];
         ::std::memcpy(lanes, &GetFirst(in), COUNT * sizeof(T));
         for (size_t i = COUNT; i < capacity; ++i)
            lanes[i] = static_cast<T>(DEF);
         return Load<DEF>(lanes);
      }
   }

   template<auto DEF, Element TO, size_t COUNT, CT::Vector FROM> LANGULUS(INLINED)
   auto LoadConversionPrefix(const FROM& in) noexcept {
      using T = TypeOf<FROM>;

      if constexpr (COUNT <= 1)
         return Load<DEF>(in);
      else if constexpr (WidenToDouble<T, TO>) {
         constexpr size_t capacity = LANGULUS_SIMD(AVX) ? 4 : 2;
         constexpr size_t lanes = COUNT < capacity ? COUNT : capacity;
         using R = decltype(Load<DEF>(Fake<const T(&)[lanes]>()));
         using ORIGINAL = decltype(Load<DEF>(in));

         // For large arrays, retain the loop fallback rather than      
         // expanding it into SIMD chunks.                              
         if constexpr (CT::SIMD<R> and (COUNT <= capacity or CT::SIMD<ORIGINAL>))
            return LoadConversionLanes<0, lanes, R>(in);
         else return No {};
      }
      else if constexpr (Same<T, TO>) {
         using R = decltype(Load<DEF>(Fake<const T(&)[COUNT]>()));
         if constexpr (CT::SIMD<R>)
            return LoadConversionLanes<DEF, COUNT, R>(in);
         else return No {};
      }
      else if constexpr (COUNT == ExtentOf<FROM>)
         return Load<DEF>(in);
      else {
         // Keep the original kernel width where narrowing could change 
         // rounding or saturation.                                     
         using R = decltype(Load<DEF>(in));
         if constexpr (CT::SIMD<R>)
            return LoadConversionLanes<DEF, COUNT, R>(in);
         else
            return No {};
      }
   }

   /// COUNT is the number of array elements requested, or zero to keep the   
   /// original register conversion policy.                                   
   template<auto DEF, Element TO, size_t COUNT, class FROM> LANGULUS(INLINED)
   auto TryConvertSIMD(const FROM& in) noexcept {
      if constexpr (CT::SIMD<FROM>)
         return ConvertSIMD<TO>(in);
      else if constexpr (CT::Vector<FROM>) {
         const auto v = LoadConversionPrefix<DEF, TO, COUNT>(in);
         if constexpr (CT::SIMD<decltype(v)>) {
            constexpr size_t lanes = WidenToDouble<TypeOf<FROM>, TO> ? COUNT : 0;
            return ConvertSIMD<TO, lanes>(v);
         }
         else return No {};
      }
      else return No {};
   }
}

namespace Langulus::SIMD
{
   /// Convert scalar/array/register, and force output to desired place       
   ///   @tparam DEF default value for setting elements outside array,        
   ///      used only if input extent is smaller than output extent           
   ///   @param val what scalar/array/register are we converting?             
   ///   @param out what scalar/array/register are we converting into?        
   ///   @attention array conversions use only the input elements that fit    
   ///      in out; a SIMD kernel may also process padding lanes              
   template<auto DEF, class INPUT, class OUTPUT>
   requires (CT::NoIntent<INPUT, OUTPUT>) LANGULUS(INLINED)
   constexpr void Convert(INPUT const& val, OUTPUT& out) noexcept {
      static_assert(CT::Typed<OUTPUT>);
      using TO = Deref<decltype(FundamentalCast(Fake<TypeOf<OUTPUT>>()))>;

      if constexpr (CT::Vector<OUTPUT>) {
         constexpr auto CO = ExtentOf<OUTPUT>;
         constexpr auto count = ExtentOf<INPUT> < CO ? ExtentOf<INPUT> : CO;

         if consteval {
            // Converting in a contexpr context                         
            Inner::StoreConstexpr(Inner::ConvertConstexpr<TO, count>(val), out);
         }
         else {
            // Converting using SIMD, hopefully                         
            // Keep the existing padding behavior when the destination  
            // is larger.                                               
            constexpr size_t requested = CT::SIMD<OUTPUT> or count < CO ? 0 : count;
            using CONVERTED_TYPE = decltype(Inner::TryConvertSIMD<DEF, TO, requested>(val));
            constexpr bool supported = CT::SIMD<CONVERTED_TYPE>;
            static_assert(supported or CT::Unsupported<CONVERTED_TYPE>,
               "Conversion kernel must return a SIMD register or No");
            constexpr auto CI = ExtentOf<CONVERTED_TYPE>;

            if constexpr (not supported or CI == 1 or CO == 1) {
               // Will always utilize the fallback converter            
               Store(Inner::ConvertConstexpr<TO, count>(val), out);
            }
            else if constexpr (CI >= count) {
               // We're able to do the conversion with a single register
               // (or SIMD is not required at all)                      
               if constexpr (CT::SIMD<OUTPUT>)
                  out = Inner::TryConvertSIMD<DEF, TO, requested>(val);
               else {
                  constexpr size_t left = CI < CO ? CI : CO;
                  using LEFTO = TO(&)[left];
                  constexpr size_t tail = CO - left;

                  auto output = reinterpret_cast<TO*>(SparseCast(out));
                  Store(
                     Inner::TryConvertSIMD<DEF, TO, requested>(val),
                     reinterpret_cast<LEFTO>(output[0])
                  );

                  if constexpr (tail) {
                     // Zero out the rest. This exception here is needed
                     // because if we route the tail it might get       
                     // handled as a scalar and get multicasted         
                     constexpr TO def = static_cast<TO>(DEF);
                     for (size_t i = left; i < CO; ++i)
                        output[i] = def;
                  }
               }
            }
            else {
               // We have to divide the conversion into multiple regs.  
               // This happens when we convert float[4] to double[4]    
               // without AVX support, for example.                     
               // Fill widening registers before running a partial or   
               // scalar tail.                                          
               constexpr bool widen = requested > 0 and not CT::SIMD<INPUT>
                  and Inner::WidenToDouble<TypeOf<INPUT>, TO>;
               constexpr size_t left = Roof2(count / 2 + (widen ? count % 2 : 0));
               static_assert(left < count, "Can't properly split the conversion");
               constexpr size_t right = count - left;
               constexpr size_t tail  = CO - count;

               using FROM   = TypeOf<INPUT>;
               using LEFTI  = const FROM(&)[left];
               using RIGHTI = const FROM(&)[right];
               using LEFTO  = TO(&)[left];
               using RIGHTO = TO(&)[right];

               // Nest the two parts so that splitting can occur        
               // statically multiple times if it has to                
               auto input = reinterpret_cast<FROM const*>(SparseCast(val));

               if constexpr (CT::SIMD<OUTPUT>) {
                  LosslessRegister<LEFTO>  out1;
                  LosslessRegister<RIGHTO> out2;
                  Convert<DEF>(reinterpret_cast<LEFTI> (input[0]),    out1);
                  Convert<DEF>(reinterpret_cast<RIGHTI>(input[left]), out2);
                  ConcatSIMD<DEF>(out1, out2, out);
               }
               else {
                  auto output = reinterpret_cast<TO*>(SparseCast(out));
                  Convert<DEF>(
                     reinterpret_cast<LEFTI>(input[0]),
                     reinterpret_cast<LEFTO>(output[0])
                  );
                  Convert<DEF>(
                     reinterpret_cast<RIGHTI>(input[left]),
                     reinterpret_cast<RIGHTO>(output[left])
                  );

                  if constexpr (tail) {
                     // Zero out the rest. This exception here is needed
                     // because if we route the tail it might get       
                     // handled as a scalar and get multicasted         
                     constexpr TO def = static_cast<TO>(DEF);
                     for (size_t i = left + right; i < CO; ++i)
                        output[i] = def;
                  }
               }
            }
         }
      }
      else GetFirst(out) = static_cast<TO>(GetFirst(val));
   }

   /// Convert scalar/array/register                                          
   ///   @tparam OUT the desired output type (lossless array by default)      
   ///   @param val what scalar/array/register are we converting?             
   template<class OUT, class VAL>
   requires CT::NoIntent<VAL, OUT> LANGULUS(INLINED)
   constexpr OUT Convert(VAL const& val) noexcept {
      OUT out;
      Convert(val, out);
      return out;
   }
}
